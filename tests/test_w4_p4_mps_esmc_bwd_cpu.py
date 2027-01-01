# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4 Phase 1 (w4p1-mps-esmc): CPU-only tests for Metal/MPS ESMC
``seqlen_offset`` RoPE and ``T0_COMPACT`` chunk-checkpointed frozen-weight F+B.

Runs 100% offline on CPU with ZERO Metal/MPS device allocation or GPU ops.
"""
from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from ariax_formers.metal import _mps_autograd as mps_autograd
from ariax_formers.metal import _mps_dispatch as mps_dispatch


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


def _make_layers(
    n_layers: int,
    c_dim: int,
    n_heads: int,
    head_dim: int,
    h_ff: int,
    *,
    ffn_gelu: bool = False,
    norm_kind: int = mps_dispatch.NORM_FULL_DIM_LN,
    with_res_scales: bool = False,
    with_biases: bool = True,
    seed: int = 202704,
) -> list[dict[str, Any]]:
    gen = torch.Generator().manual_seed(seed)
    hd = n_heads * head_dim
    qk_dim = hd if norm_kind == mps_dispatch.NORM_FULL_DIM_LN else head_dim
    layers: list[dict[str, Any]] = []
    for li in range(n_layers):
        layer: dict[str, Any] = {
            "attn_ln_g": (1.0 + 0.1 * torch.randn((c_dim,), generator=gen)).detach(),
            "w_qkv": (0.12 * torch.randn((3 * hd, c_dim), generator=gen)).detach(),
            "w_o": (0.12 * torch.randn((c_dim, hd), generator=gen)).detach(),
            "ffn_ln_g": (1.0 + 0.1 * torch.randn((c_dim,), generator=gen)).detach(),
            "w_down": (0.12 * torch.randn((c_dim, h_ff), generator=gen)).detach(),
        }
        if with_biases:
            layer["attn_ln_b"] = (0.05 * torch.randn((c_dim,), generator=gen)).detach()
            layer["b_qkv"] = (0.04 * torch.randn((3 * hd,), generator=gen)).detach()
            layer["b_o"] = (0.04 * torch.randn((c_dim,), generator=gen)).detach()
            layer["ffn_ln_b"] = (0.05 * torch.randn((c_dim,), generator=gen)).detach()
            layer["b_down_or_2"] = (0.04 * torch.randn((c_dim,), generator=gen)).detach()
        if norm_kind != mps_dispatch.NORM_NONE:
            layer["q_norm_g"] = (1.0 + 0.1 * torch.randn((qk_dim,), generator=gen)).detach()
            layer["k_norm_g"] = (1.0 + 0.1 * torch.randn((qk_dim,), generator=gen)).detach()
            if norm_kind in (mps_dispatch.NORM_FULL_DIM_LN, mps_dispatch.NORM_HEAD_LN) and with_biases:
                layer["q_norm_b"] = (0.03 * torch.randn((qk_dim,), generator=gen)).detach()
                layer["k_norm_b"] = (0.03 * torch.randn((qk_dim,), generator=gen)).detach()
        if ffn_gelu:
            layer["w_1"] = (0.12 * torch.randn((h_ff, c_dim), generator=gen)).detach()
            if with_biases:
                layer["b_1"] = (0.04 * torch.randn((h_ff,), generator=gen)).detach()
        else:
            layer["w_gate"] = (0.12 * torch.randn((h_ff, c_dim), generator=gen)).detach()
            layer["w_val"] = (0.12 * torch.randn((h_ff, c_dim), generator=gen)).detach()
        if with_res_scales:
            layer["attn_res_scale"] = 0.65 + 0.1 * li
            layer["ffn_res_scale"] = 0.8 + 0.05 * li
        layers.append(layer)
    return layers


def _stock_esmc_rope_ref(
    x: torch.Tensor,
    layers: list[dict[str, Any]],
    *,
    n_heads: int,
    head_dim: int,
    seqlen_offset: int = 0,
    rope_base: float = 10000.0,
    rope_interleaved: bool = False,
    causal: bool = False,
    key_mask_u8: torch.Tensor | None = None,
    seq_id_i32: torch.Tensor | None = None,
    norm_kind: int = mps_dispatch.NORM_FULL_DIM_LN,
    ffn_gelu: bool = False,
    final_ln_g: torch.Tensor | None = None,
    final_ln_b: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Explicit stock PyTorch reference with RoPE starting at ``seqlen_offset``."""
    bsz, seq_len, c_dim = x.shape
    hd = n_heads * head_dim
    half_d = head_dim // 2
    inv_freq = 1.0 / (rope_base ** (torch.arange(0, half_d, dtype=torch.float32) * (2.0 / float(head_dim))))
    pos = torch.arange(seqlen_offset, seqlen_offset + seq_len, dtype=torch.float32)
    freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(freqs).unsqueeze(0).unsqueeze(2)
    sin = torch.sin(freqs).unsqueeze(0).unsqueeze(2)
    scale = 1.0 / math.sqrt(float(head_dim))

    def _rope(t: torch.Tensor) -> torch.Tensor:
        if rope_interleaved:
            t0, t1 = t[..., 0::2], t[..., 1::2]
            return torch.stack((t0 * cos - t1 * sin, t0 * sin + t1 * cos), dim=-1).flatten(-2)
        t0, t1 = t[..., :half_d], t[..., half_d:]
        return torch.cat((t0 * cos - t1 * sin, t0 * sin + t1 * cos), dim=-1)

    def _qkn(t: torch.Tensor, g: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor:
        if norm_kind == mps_dispatch.NORM_NONE or g is None:
            return t
        if norm_kind == mps_dispatch.NORM_FULL_DIM_LN:
            return F.layer_norm(
                t.reshape(bsz, seq_len, hd), (hd,), g.float(), b.float() if b is not None else None, eps
            ).reshape(bsz, seq_len, n_heads, head_dim)
        if norm_kind == mps_dispatch.NORM_HEAD_LN:
            return F.layer_norm(t, (head_dim,), g.float(), b.float() if b is not None else None, eps)
        out = t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps) * g.float()
        return out + b.float() if b is not None else out

    h = x.float()
    for lw in layers:
        xn = F.layer_norm(
            h, (c_dim,), lw["attn_ln_g"].float(), lw["attn_ln_b"].float() if "attn_ln_b" in lw else None, eps
        )
        qkv = F.linear(xn, lw["w_qkv"].float(), lw["b_qkv"].float() if "b_qkv" in lw else None)
        q, k, v = torch.split(qkv, hd, dim=-1)
        q = _rope(_qkn(q.reshape(bsz, seq_len, n_heads, head_dim), lw.get("q_norm_g"), lw.get("q_norm_b")))
        k = _rope(_qkn(k.reshape(bsz, seq_len, n_heads, head_dim), lw.get("k_norm_g"), lw.get("k_norm_b")))
        v = v.reshape(bsz, seq_len, n_heads, head_dim)
        sc = torch.matmul(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3).transpose(-1, -2)) * scale
        if causal:
            cm = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(cm.unsqueeze(0).unsqueeze(0), float("-inf"))
        if key_mask_u8 is not None:
            sc = sc.masked_fill((key_mask_u8 == 0).unsqueeze(1).unsqueeze(2), float("-inf"))
        elif seq_id_i32 is not None:
            qi = seq_id_i32.unsqueeze(2)
            ki = seq_id_i32.unsqueeze(1)
            valid = (qi >= 0) & (ki >= 0) & (qi == ki)
            sc = sc.masked_fill((~valid).unsqueeze(1), float("-inf"))
        all_bad = (torch.isinf(sc) & (sc < 0)).all(dim=-1, keepdim=True)
        probs = torch.softmax(torch.where(all_bad, torch.zeros_like(sc), sc), dim=-1)
        probs = torch.where(all_bad, torch.zeros_like(probs), probs)
        ao = torch.matmul(probs, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(bsz, seq_len, hd)
        ar = float(lw.get("attn_res_scale", 1.0))
        h = h + (1.0 if ar == 0.0 else ar) * F.linear(
            ao, lw["w_o"].float(), lw["b_o"].float() if "b_o" in lw else None
        )
        fn = F.layer_norm(
            h, (c_dim,), lw["ffn_ln_g"].float(), lw["ffn_ln_b"].float() if "ffn_ln_b" in lw else None, eps
        )
        if ffn_gelu:
            act = F.gelu(F.linear(fn, lw["w_1"].float(), lw["b_1"].float() if "b_1" in lw else None))
        else:
            act = F.silu(F.linear(fn, lw["w_gate"].float())) * F.linear(fn, lw["w_val"].float())
        fr = float(lw.get("ffn_res_scale", 1.0))
        h = h + (1.0 if fr == 0.0 else fr) * F.linear(
            act, lw["w_down"].float(), lw["b_down_or_2"].float() if "b_down_or_2" in lw else None
        )
    if final_ln_g is not None:
        h = F.layer_norm(
            h, (c_dim,), final_ln_g.float(), final_ln_b.float() if final_ln_b is not None else None, eps
        )
    return h.to(x.dtype)


@pytest.fixture(autouse=True)
def _reset_autograd_stats() -> Any:
    mps_autograd.reset_mps_autograd_stats()
    yield
    mps_autograd.reset_mps_autograd_stats()


@pytest.mark.parametrize("offset", [0, 17, 128])
@pytest.mark.parametrize("mask_mode", ["none", "key_mask", "seq_id"])
@pytest.mark.parametrize("rope_interleaved", [False, True])
def test_esmc_stack_fwd_seqlen_offset_parity(
    offset: int,
    mask_mode: str,
    rope_interleaved: bool,
) -> None:
    torch.manual_seed(101)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 7, 2, 16, 32, 2
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=202)
    km = None
    sid = None
    if mask_mode == "key_mask":
        km = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0, 0]], dtype=torch.uint8)
    elif mask_mode == "seq_id":
        sid = torch.tensor([[0, 0, 0, 1, 1, -1, -1], [0, 0, 1, 1, 1, 1, -1]], dtype=torch.int32)

    ref = _stock_esmc_rope_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        seqlen_offset=offset,
        rope_interleaved=rope_interleaved,
        key_mask_u8=km,
        seq_id_i32=sid,
    )
    got, _ = mps_dispatch.esmc_stack_fwd(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        key_mask_u8=km,
        seq_id_i32=sid,
        rope_interleaved=rope_interleaved,
        seqlen_offset=offset,
    )
    assert _cos_sim(got, ref) >= 0.999999
    assert float((got - ref).abs().max().item()) < 1e-5

    if offset == 17:
        # Self-attention RoPE is relative (shift-invariant: (p_i+K)-(p_j+K) == p_i-p_j),
        # so verify the offset table itself differs strictly from 0 AND matches slicing [17:17+L],
        # while the full self-attention output matches offset=0 up to floating-point rounding.
        cos_0, sin_0 = mps_dispatch._build_rope_cos_sin(seq_len, head_dim, 10000.0, x.device, seqlen_offset=0)
        cos_17, sin_17 = mps_dispatch._build_rope_cos_sin(seq_len, head_dim, 10000.0, x.device, seqlen_offset=17)
        cos_full, sin_full = mps_dispatch._build_rope_cos_sin(17 + seq_len, head_dim, 10000.0, x.device, seqlen_offset=0)
        assert float((cos_17 - cos_0).abs().max().item()) > 0.5
        assert float((sin_17 - sin_0).abs().max().item()) > 0.5
        assert torch.allclose(cos_17, cos_full[17:], atol=1e-6, rtol=1e-6)
        assert torch.allclose(sin_17, sin_full[17:], atol=1e-6, rtol=1e-6)

        got_zero, _ = mps_dispatch.esmc_stack_fwd(
            x,
            layers,
            n_heads=n_heads,
            head_dim=head_dim,
            key_mask_u8=km,
            seq_id_i32=sid,
            rope_interleaved=rope_interleaved,
            seqlen_offset=0,
        )
        assert _cos_sim(got, got_zero) >= 0.999999
        assert float((got - got_zero).abs().max().item()) < 1e-4


def test_esmc_stack_fwd_and_w8_native_seqlen_offset_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native MPS esmc_stack_fwd receives shifted RoPE tables; w8 bypasses esmc_attn when offset != 0."""
    import types

    fake_dev = types.SimpleNamespace(type="mps", index=0)

    class _FakeMps(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> _FakeMps:
            return data.as_subclass(cls)

        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_dev

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            kw = dict(kwargs)
            dev = kw.pop("device", None)
            if args and (args[0] is fake_dev or getattr(args[0], "type", None) == "mps"):
                args = args[1:]
            if dev is fake_dev or getattr(dev, "type", None) == "mps":
                dt = kw.pop("dtype", None)
                base = self.as_subclass(torch.Tensor)
                return _FakeMps(base.to(dtype=dt) if dt is not None else base)
            return super().to(*args, **kwargs)

    bsz, seq_len, n_heads, head_dim, h_ff = 1, 5, 1, 64, 128
    c_dim = n_heads * head_dim
    x = _FakeMps(torch.randn(bsz, seq_len, c_dim))
    layers = _make_layers(1, c_dim, n_heads, head_dim, h_ff, seed=1414)

    monkeypatch.setattr(
        mps_dispatch,
        "_mps_cast_w",
        lambda t, _dev, dt, **_kw: _FakeMps((t.as_subclass(torch.Tensor) if isinstance(t, _FakeMps) else t).to(dtype=dt)),
    )

    orig_build = mps_dispatch._build_rope_cos_sin
    rope_offsets_seen: list[int] = []

    def _spy_build(sl: int, hd: int, rb: float, dev: Any, *, seqlen_offset: int = 0) -> tuple[Any, Any]:
        rope_offsets_seen.append(seqlen_offset)
        eff_dev = torch.device("cpu") if dev is fake_dev else dev
        c_t, s_t = orig_build(sl, hd, rb, eff_dev, seqlen_offset=seqlen_offset)
        return _FakeMps(c_t), _FakeMps(s_t)

    monkeypatch.setattr(mps_dispatch, "_build_rope_cos_sin", _spy_build)
    seen_cos_sin: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _stub_stack_fwd(a0, cos_t, sin_t, *_rest):
        seen_cos_sin.append((cos_t.as_subclass(torch.Tensor).clone(), sin_t.as_subclass(torch.Tensor).clone()))
        return a0, None

    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: types.SimpleNamespace(esmc_stack_fwd=_stub_stack_fwd))
    mps_dispatch.esmc_stack_fwd(x, layers, n_heads=n_heads, head_dim=head_dim, seqlen_offset=17)
    exp_cos, exp_sin = orig_build(seq_len, head_dim, 10000.0, torch.device("cpu"), seqlen_offset=17)
    assert rope_offsets_seen == [17]
    assert len(seen_cos_sin) == 1
    assert torch.allclose(seen_cos_sin[0][0], exp_cos, atol=1e-6, rtol=1e-6)
    assert torch.allclose(seen_cos_sin[0][1], exp_sin, atol=1e-6, rtol=1e-6)

    # Verify esmc_stack_w8_fwd bypasses ext.esmc_attn (no offset param) when seqlen_offset > 0.
    attn_calls = 0

    def _stub_esmc_attn(*_a, **_kw):
        nonlocal attn_calls
        attn_calls += 1
        raise AssertionError("ext.esmc_attn must not be used when seqlen_offset > 0")

    rope_offsets_seen.clear()
    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: types.SimpleNamespace(esmc_attn=_stub_esmc_attn))
    monkeypatch.setattr(mps_dispatch, "w8_enabled_for_role", lambda _role: True)
    monkeypatch.setattr(mps_dispatch, "w8_bridge_ready", lambda _dev, _fmt=None: True)
    monkeypatch.setattr(mps_dispatch, "w8_linear_mps", lambda *_a, **_kw: None)

    out_w8 = mps_dispatch.esmc_stack_w8_fwd(x, layers, n_heads=n_heads, head_dim=head_dim, seqlen_offset=17)
    assert out_w8 is None  # declined cleanly at w8_linear_mps stub
    assert attn_calls == 0
    assert rope_offsets_seen == [17]


@pytest.mark.parametrize("bad_offset", [-1, -17, True, False, 1.5])
def test_seqlen_offset_rejects_invalid_values(bad_offset: Any) -> None:
    x = torch.randn(1, 3, 16)
    layers = _make_layers(1, 16, 1, 16, 32)
    with pytest.raises(ValueError):
        mps_dispatch._build_rope_cos_sin(3, 16, 10000.0, x.device, seqlen_offset=bad_offset)
    with pytest.raises(ValueError):
        mps_dispatch._esmc_stack_ref(x, layers, n_heads=1, head_dim=16, seqlen_offset=bad_offset)
    with pytest.raises(ValueError):
        mps_dispatch.esmc_stack_fwd(x, layers, n_heads=1, head_dim=16, seqlen_offset=bad_offset)
    with pytest.raises(ValueError):
        mps_dispatch.esmc_stack_w8_fwd(x, layers, n_heads=1, head_dim=16, seqlen_offset=bad_offset)
    with pytest.raises(ValueError):
        mps_dispatch.esmc_stack_frozen_bwd_fwd(x, layers, n_heads=1, head_dim=16, seqlen_offset=bad_offset)


@pytest.mark.parametrize("offset", [0, 17, 128])
def test_frozen_bwd_rope_offset_fwd_and_dx_parity(offset: int) -> None:
    torch.manual_seed(303)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 6, 2, 16, 32, 3
    c_dim = n_heads * head_dim
    x_base = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=404)

    x_ref = x_base.clone().requires_grad_(True)
    y_ref, _ = mps_dispatch._esmc_stack_ref(
        x_ref, layers, n_heads=n_heads, head_dim=head_dim, seqlen_offset=offset
    )
    y_ref.backward(grad_out)

    x_got = x_base.clone().requires_grad_(True)
    y_got = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_got, layers, n_heads=n_heads, head_dim=head_dim, seqlen_offset=offset, chunk_layers=2
    )
    assert y_got is not None
    y_got.backward(grad_out)
    assert x_got.grad is not None and x_ref.grad is not None
    assert _cos_sim(y_got, y_ref) >= 0.99999
    assert _cos_sim(x_got.grad, x_ref.grad) >= 0.99999
    assert float((x_got.grad - x_ref.grad).abs().max().item()) < 1e-4


@pytest.mark.parametrize(
    "mask_case",
    ["multichain_pad_seqid", "all_masked_key_mask_lane", "causal_with_pad_seqid"],
)
def test_frozen_bwd_nan_safe_all_masked_rows(mask_case: str) -> None:
    torch.manual_seed(505)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 7, 2, 16, 32, 3
    c_dim = n_heads * head_dim
    x_base = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=606)

    km = None
    sid = None
    causal = False
    if mask_case == "multichain_pad_seqid":
        sid = torch.tensor([[0, 0, -1, 1, 1, 1, -1], [-1, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    elif mask_case == "all_masked_key_mask_lane":
        km = torch.tensor([[1, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]], dtype=torch.uint8)
    else:
        sid = torch.tensor([[0, 0, 1, 1, -1, -1, -1], [-1, 0, 0, -1, 1, 1, -1]], dtype=torch.int32)
        causal = True

    x_ref = x_base.clone().requires_grad_(True)
    y_ref, _ = mps_dispatch._esmc_stack_ref(
        x_ref,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        key_mask_u8=km,
        seq_id_i32=sid,
        causal=causal,
        seqlen_offset=17,
    )
    y_ref.backward(grad_out)

    km_mut = km.clone() if km is not None else None
    sid_mut = sid.clone() if sid is not None else None
    x_got = x_base.clone().requires_grad_(True)
    y_got = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_got,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        key_mask_u8=km_mut,
        seq_id_i32=sid_mut,
        causal=causal,
        seqlen_offset=17,
        chunk_layers=2,
    )
    assert y_got is not None
    # Mutating caller mask storage between fwd and bwd must not affect snapshot.
    if km_mut is not None:
        km_mut.zero_()
    if sid_mut is not None:
        sid_mut.fill_(-1)
    y_got.backward(grad_out)

    assert torch.isfinite(y_got).all()
    assert x_got.grad is not None and torch.isfinite(x_got.grad).all()
    assert torch.isfinite(y_ref).all() and x_ref.grad is not None and torch.isfinite(x_ref.grad).all()
    assert _cos_sim(y_got, y_ref) >= 0.99999
    assert _cos_sim(x_got.grad, x_ref.grad) >= 0.99999
    assert float((x_got.grad - x_ref.grad).abs().max().item()) < 1e-4


@pytest.mark.parametrize("ffn_gelu", [False, True])
@pytest.mark.parametrize(
    "norm_kind",
    [
        mps_dispatch.NORM_NONE,
        mps_dispatch.NORM_HEAD_RMS,
        mps_dispatch.NORM_FULL_DIM_LN,
        mps_dispatch.NORM_HEAD_LN,
    ],
)
def test_frozen_bwd_variants_final_ln_and_res_scales(ffn_gelu: bool, norm_kind: int) -> None:
    torch.manual_seed(707)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 5, 2, 16, 32, 3
    c_dim = n_heads * head_dim
    x_base = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    layers = _make_layers(
        n_layers,
        c_dim,
        n_heads,
        head_dim,
        h_ff,
        ffn_gelu=ffn_gelu,
        norm_kind=norm_kind,
        with_res_scales=True,
        seed=808,
    )
    fln_g = (1.0 + 0.2 * torch.randn(c_dim)).detach()
    fln_b = (0.15 * torch.randn(c_dim)).detach()

    x_ref = x_base.clone().requires_grad_(True)
    y_ref, _ = mps_dispatch._esmc_stack_ref(
        x_ref,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        norm_kind=norm_kind,
        rope_interleaved=ffn_gelu,
        ffn_gelu=ffn_gelu,
    )
    y_ref.backward(grad_out)

    x_got = x_base.clone().requires_grad_(True)
    y_got = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_got,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        norm_kind=norm_kind,
        rope_interleaved=ffn_gelu,
        ffn_gelu=ffn_gelu,
        chunk_layers=2,
    )
    assert y_got is not None
    y_got.backward(grad_out)
    assert x_got.grad is not None and x_ref.grad is not None
    assert _cos_sim(y_got, y_ref) >= 0.99999
    assert _cos_sim(x_got.grad, x_ref.grad) >= 0.99999
    assert float((x_got.grad - x_ref.grad).abs().max().item()) < 1e-4
    assert fln_g.grad is None and fln_b.grad is None
    for layer in layers:
        for v in layer.values():
            if isinstance(v, torch.Tensor):
                assert v.grad is None


def test_frozen_bwd_multichunk_boundaries_zero_param_grad_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(909)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 6, 2, 16, 32, 6
    c_dim = n_heads * head_dim
    x_base = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, with_res_scales=True, seed=1010)
    fln_g = (1.0 + 0.1 * torch.randn(c_dim)).detach()
    fln_b = (0.1 * torch.randn(c_dim)).detach()

    # Spy directly on make_esmc_frozen_bwd_fn to verify chunk_fwd_fn call count and ctx.saved_tensors length.
    orig_make = mps_autograd.make_esmc_frozen_bwd_fn
    chunk_calls: list[tuple[int, bool]] = []
    saved_ctx_len: list[int] = []
    has_legacy_attr: list[bool] = []

    def _spy_make(chunk_fwd_fn: Any, *args: Any, **kwargs: Any) -> Any:
        def _wrapped_chunk_fwd(x_in: Any, chunk: list[dict[str, Any]], *, apply_final_ln: bool) -> Any:
            chunk_calls.append((len(chunk), apply_final_ln))
            return chunk_fwd_fn(x_in, chunk, apply_final_ln=apply_final_ln)

        fn_cls = orig_make(_wrapped_chunk_fwd, *args, **kwargs)
        orig_fwd = fn_cls.forward
        orig_bwd = fn_cls.backward

        @staticmethod
        def _spy_fwd(ctx: Any, x_in: Any) -> Any:
            out = orig_fwd(ctx, x_in)
            has_legacy_attr.append(hasattr(ctx, "chunk_inputs"))
            return out

        @staticmethod
        def _spy_bwd(ctx: Any, grad_out: Any) -> Any:
            saved_ctx_len.append(len(ctx.saved_tensors))
            return orig_bwd(ctx, grad_out)

        fn_cls.forward = _spy_fwd
        fn_cls.backward = _spy_bwd
        return fn_cls

    monkeypatch.setattr(mps_autograd, "make_esmc_frozen_bwd_fn", _spy_make)

    x_ref = x_base.clone().requires_grad_(True)
    y_ref, _ = mps_dispatch._esmc_stack_ref(
        x_ref, layers, n_heads=n_heads, head_dim=head_dim, final_ln_g=fln_g, final_ln_b=fln_b
    )
    y_ref.backward(grad_out)

    stats0 = mps_autograd.get_mps_autograd_stats()
    assert stats0["esmc_frozen_bwd_fwd"] == 0
    assert stats0["esmc_frozen_bwd_bwd"] == 0

    x_got = x_base.clone().requires_grad_(True)
    y_got = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_got,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        chunk_layers=2,
    )
    assert y_got is not None
    assert chunk_calls == [(2, False), (2, False), (2, True)]
    assert has_legacy_attr == [False]

    stats1 = mps_autograd.get_mps_autograd_stats()
    assert stats1["esmc_frozen_bwd_fwd"] == 1
    assert stats1["esmc_frozen_bwd_bwd"] == 0

    y_got.backward(grad_out)
    assert saved_ctx_len == [3]
    stats2 = mps_autograd.get_mps_autograd_stats()
    assert stats2["esmc_frozen_bwd_fwd"] == 1
    assert stats2["esmc_frozen_bwd_bwd"] == 1

    assert x_got.grad is not None and x_ref.grad is not None
    assert _cos_sim(y_got, y_ref) >= 0.99999
    assert _cos_sim(x_got.grad, x_ref.grad) >= 0.99999
    assert fln_g.grad is None and fln_b.grad is None
    for layer in layers:
        for v in layer.values():
            if isinstance(v, torch.Tensor):
                assert v.grad is None

    mps_autograd.reset_mps_autograd_stats()
    stats3 = mps_autograd.get_mps_autograd_stats()
    assert stats3["esmc_frozen_bwd_fwd"] == 0
    assert stats3["esmc_frozen_bwd_bwd"] == 0


def test_frozen_bwd_declines_trainable_weights_cleanly() -> None:
    bsz, seq_len, n_heads, head_dim, h_ff = 1, 4, 1, 16, 32
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim, requires_grad=True)

    layers_w = _make_layers(2, c_dim, n_heads, head_dim, h_ff, seed=111)
    layers_w[1]["w_qkv"] = layers_w[1]["w_qkv"].clone().requires_grad_(True)
    assert mps_dispatch.esmc_stack_frozen_bwd_fwd(x, layers_w, n_heads=n_heads, head_dim=head_dim) is None

    layers_ok = _make_layers(2, c_dim, n_heads, head_dim, h_ff, seed=112)
    fln_g = torch.ones(c_dim, requires_grad=True)
    assert mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x, layers_ok, n_heads=n_heads, head_dim=head_dim, final_ln_g=fln_g
    ) is None

    fln_b = torch.zeros(c_dim, requires_grad=True)
    assert mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x, layers_ok, n_heads=n_heads, head_dim=head_dim, final_ln_g=torch.ones(c_dim), final_ln_b=fln_b
    ) is None

    stats = mps_autograd.get_mps_autograd_stats()
    assert stats["esmc_frozen_bwd_fwd"] == 0
    assert stats["esmc_frozen_bwd_bwd"] == 0


def test_frozen_bwd_preserves_orig_dtype_fp16() -> None:
    torch.manual_seed(1212)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 1, 5, 2, 16, 32, 2
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim, dtype=torch.float16, requires_grad=True)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.float16)
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=1313)

    y = mps_dispatch.esmc_stack_frozen_bwd_fwd(x, layers, n_heads=n_heads, head_dim=head_dim, chunk_layers=1)
    assert y is not None and y.dtype == torch.float16
    y.backward(grad_out)
    assert x.grad is not None and x.grad.dtype == torch.float16
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()


def test_frozen_bwd_save_for_backward_detects_inplace_mutation() -> None:
    torch.manual_seed(1515)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 1, 4, 2, 16, 32, 4
    c_dim = n_heads * head_dim
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=1616)
    x_leaf = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32, requires_grad=True)
    x = x_leaf + 0.0
    grad_out = torch.randn_like(x)

    y = mps_dispatch.esmc_stack_frozen_bwd_fwd(x, layers, n_heads=n_heads, head_dim=head_dim, chunk_layers=2)
    assert y is not None
    x.zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.backward(grad_out)


def test_frozen_bwd_nan_pad_tokens_and_masked_kv_stay_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1717)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 1, 4, 2, 16, 32, 2
    c_dim = n_heads * head_dim
    hd = n_heads * head_dim
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=1818)
    x_base = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    grad_out[:, 3, :] = 0.0

    # 1. seq_id = [0, 0, 0, -1] with NaN directly in x[:, 3, :] and zero grad at pos 3.
    sid = torch.tensor([[0, 0, 0, -1]], dtype=torch.int32)
    x_clean = x_base.clone().requires_grad_(True)
    y_clean = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_clean, layers, n_heads=n_heads, head_dim=head_dim, seq_id_i32=sid, chunk_layers=n_layers
    )
    assert y_clean is not None
    y_clean.backward(grad_out)

    x_nan = x_base.clone()
    x_nan[:, 3, :] = float("nan")
    x_nan.requires_grad_(True)
    y_nan = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_nan, layers, n_heads=n_heads, head_dim=head_dim, seq_id_i32=sid, chunk_layers=n_layers
    )
    assert y_nan is not None
    y_nan.backward(grad_out)
    assert x_nan.grad is not None and x_clean.grad is not None
    assert torch.isfinite(x_nan.grad[:, :3, :]).all()
    torch.testing.assert_close(x_nan.grad[:, :3, :], x_clean.grad[:, :3, :], atol=1e-5, rtol=1e-5)

    # 2. key_mask = [1, 1, 1, 0] with NaN injected into masked key 3's K/V projections.
    # (Preserves key-only mask semantics where all queries remain active.)
    km = torch.tensor([[1, 1, 1, 0]], dtype=torch.uint8)
    x_km_clean = x_base.clone().requires_grad_(True)
    y_km_clean = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_km_clean, layers, n_heads=n_heads, head_dim=head_dim, key_mask_u8=km, chunk_layers=n_layers
    )
    assert y_km_clean is not None
    y_km_clean.backward(grad_out)

    orig_linear = F.linear

    def _poison_masked_kv(inp: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        out = orig_linear(inp, w, bias)
        if w.shape[0] == 3 * hd and out.requires_grad:
            mask = torch.zeros_like(out, dtype=torch.bool)
            mask[:, 3, hd:] = True
            return torch.where(mask, torch.full_like(out, float("nan")), out)
        return out

    x_km_nan = x_base.clone().requires_grad_(True)
    y_km_nan = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_km_nan, layers, n_heads=n_heads, head_dim=head_dim, key_mask_u8=km, chunk_layers=n_layers
    )
    assert y_km_nan is not None
    monkeypatch.setattr(F, "linear", _poison_masked_kv)
    y_km_nan.backward(grad_out)
    monkeypatch.undo()
    assert x_km_nan.grad is not None and x_km_clean.grad is not None
    assert torch.isfinite(x_km_nan.grad).all()
    torch.testing.assert_close(x_km_nan.grad, x_km_clean.grad, atol=1e-5, rtol=1e-5)

    # 3. key_mask = [0, 1, 1, 0] with NaN at fallback key 0 in K/V stays finite.
    km_fb = torch.tensor([[0, 1, 1, 0]], dtype=torch.uint8)
    x_fb_clean = x_base.clone().requires_grad_(True)
    y_fb_clean = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_fb_clean, layers, n_heads=n_heads, head_dim=head_dim, key_mask_u8=km_fb, chunk_layers=n_layers
    )
    assert y_fb_clean is not None
    y_fb_clean.backward(grad_out)

    def _poison_fb_kv(inp: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        out = orig_linear(inp, w, bias)
        if w.shape[0] == 3 * hd and out.requires_grad:
            mask = torch.zeros_like(out, dtype=torch.bool)
            mask[:, 0, hd:] = True
            return torch.where(mask, torch.full_like(out, float("nan")), out)
        return out

    x_fb_nan = x_base.clone().requires_grad_(True)
    y_fb_nan = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_fb_nan, layers, n_heads=n_heads, head_dim=head_dim, key_mask_u8=km_fb, chunk_layers=n_layers
    )
    assert y_fb_nan is not None
    monkeypatch.setattr(F, "linear", _poison_fb_kv)
    y_fb_nan.backward(grad_out)
    assert x_fb_nan.grad is not None and x_fb_clean.grad is not None
    assert torch.isfinite(x_fb_nan.grad).all()
    torch.testing.assert_close(x_fb_nan.grad, x_fb_clean.grad, atol=1e-5, rtol=1e-5)


def test_frozen_bwd_bf16_native_fused_w12_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1919)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 6, 2, 16, 64, 3
    c_dim = n_heads * head_dim
    base_layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, ffn_gelu=False, seed=2020)
    bf16_layers: list[dict[str, Any]] = []
    for lw in base_layers:
        fused: dict[str, Any] = {
            "attn_ln_g": lw["attn_ln_g"].detach().clone(),
            "w_qkv": lw["w_qkv"].to(torch.bfloat16).detach(),
            "w_o": lw["w_o"].to(torch.bfloat16).detach(),
            "ffn_ln_g": lw["ffn_ln_g"].detach().clone(),
            "w_12": torch.cat([lw["w_gate"], lw["w_val"]], dim=0).to(torch.bfloat16).detach(),
            "w_down": lw["w_down"].to(torch.bfloat16).detach(),
        }
        for k in ("attn_ln_b", "b_qkv", "b_o", "ffn_ln_b", "b_down_or_2", "q_norm_g", "k_norm_g", "q_norm_b", "k_norm_b"):
            if k in lw:
                fused[k] = lw[k].detach().clone()
        bf16_layers.append(fused)

    x_base = torch.randn(bsz, seq_len, c_dim, dtype=torch.bfloat16)
    grad_out = torch.randn(bsz, seq_len, c_dim, dtype=torch.bfloat16)

    x_ref = x_base.float().clone().requires_grad_(True)
    y_ref, _ = mps_dispatch._esmc_stack_ref(x_ref, base_layers, n_heads=n_heads, head_dim=head_dim)
    y_ref.backward(grad_out.float())

    seen_linear: list[tuple[tuple[int, ...], torch.dtype]] = []
    orig_linear = F.linear

    def _spy_linear(inp: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        seen_linear.append((tuple(w.shape), w.dtype))
        return orig_linear(inp, w, bias)

    x_got = x_base.clone().requires_grad_(True)
    y_got = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x_got, bf16_layers, n_heads=n_heads, head_dim=head_dim, chunk_layers=2
    )
    assert y_got is not None and y_got.dtype == torch.bfloat16
    monkeypatch.setattr(F, "linear", _spy_linear)
    y_got.backward(grad_out)
    monkeypatch.undo()

    assert x_got.grad is not None and x_got.grad.dtype == torch.bfloat16
    assert _cos_sim(y_got, y_ref) >= 0.9995
    assert _cos_sim(x_got.grad, x_ref.grad) >= 0.9990
    # Every replayed linear GEMM kept its native BF16 weight dtype, and w_12 ran fused once per layer.
    assert len(seen_linear) == 4 * n_layers
    assert all(dt == torch.bfloat16 for _, dt in seen_linear)
    assert sum(1 for sh, _ in seen_linear if sh == (2 * h_ff, c_dim)) == n_layers
    assert sum(1 for sh, _ in seen_linear if sh == (h_ff, c_dim)) == 0
    for lw in bf16_layers:
        for v in lw.values():
            if isinstance(v, torch.Tensor):
                assert v.grad is None


def test_mps_seqlen_offset_exact_fp32_bound() -> None:
    max_off = 1 << 23
    assert mps_dispatch.MAX_ROPE_SEQLEN_OFFSET == max_off
    with pytest.raises(ValueError):
        mps_dispatch._validate_seqlen_offset(max_off + 1)
    with pytest.raises(ValueError):
        mps_dispatch._build_rope_cos_sin(4, 16, 10000.0, torch.device("cpu"), seqlen_offset=max_off + 1)

    cos_t, sin_t = mps_dispatch._build_rope_cos_sin(4, 16, 10000.0, torch.device("cpu"), seqlen_offset=max_off)
    assert cos_t.shape == (4, 8) and sin_t.shape == (4, 8)
    angles = torch.atan2(sin_t, cos_t)
    # Adjacent positions t = 0, 1, 2, 3 must remain strictly distinct at max_off.
    for i in range(3):
        assert float((angles[i + 1] - angles[i]).abs().max().item()) > 1e-4


def test_mps_esmc_frozen_bwd_detects_inplace_weight_mutation_between_fwd_and_bwd() -> None:
    """In-place mutation of frozen weights between forward and backward must raise, not return stale dx."""
    torch.manual_seed(911)
    n_layers, n_heads, head_dim, h_ff = 4, 2, 16, 64
    c_dim = n_heads * head_dim
    layers = _make_layers(n_layers, c_dim, n_heads, head_dim, h_ff, seed=911)
    x = torch.randn(1, 6, c_dim, dtype=torch.float32, requires_grad=True)
    y = mps_dispatch.esmc_stack_frozen_bwd_fwd(
        x, layers, n_heads=n_heads, head_dim=head_dim, chunk_layers=2
    )
    assert y is not None
    # Mutate a frozen weight in-place (as load_state_dict(..., assign=False) does).
    with torch.no_grad():
        layers[1]["w_qkv"].add_(0.5)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()
