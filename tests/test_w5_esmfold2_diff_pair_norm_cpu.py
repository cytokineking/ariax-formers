# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Wave 5 ESMFold2 pair_norm.bias, Biohub DiT adapters, and combine offset."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F


class _AdaptiveLayerNorm(nn.Module):
    """Exact mirror of EvolutionaryScale/transformers@ef32577 AdaptiveLayerNorm."""

    def __init__(self, d_model: int, d_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.eps = eps
        self.s_scale = nn.Parameter(torch.ones(d_cond))
        self.s_gate = nn.Linear(d_cond, d_model, bias=True)
        self.s_shift = nn.Linear(d_cond, d_model, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_norm = F.layer_norm(a, (self.d_model,), None, None, self.eps)
        s_norm = F.layer_norm(s, (self.d_cond,), self.s_scale, None, self.eps)
        return torch.sigmoid(self.s_gate(s_norm)) * a_norm + self.s_shift(s_norm)


class _AttentionPairBias(nn.Module):
    """Exact mirror of EvolutionaryScale/transformers@ef32577 AttentionPairBias."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        d_cond: int,
        *,
        pair_norm_bias: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        self.adaln = _AdaptiveLayerNorm(d_model, d_cond, eps=eps)
        self.out_gate = nn.Linear(d_cond, d_model, bias=True)
        nn.init.zeros_(self.out_gate.weight)
        nn.init.constant_(self.out_gate.bias, -2.0)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if d_pair > 0:
            self.pair_norm = nn.LayerNorm(d_pair, elementwise_affine=True, bias=pair_norm_bias, eps=eps)
            self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.adaln(a, s)
        q = self.q_proj(h).view(*h.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        k, v = self.kv_proj(h).chunk(2, dim=-1)
        k = k.view(*h.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        v = v.view(*h.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        g = torch.sigmoid(self.g_proj(h)).view(*h.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        scores = scores + self.pair_bias_proj(self.pair_norm(z)).permute(0, 3, 1, 2)
        if attention_mask is not None:
            scores = scores + (1.0 - attention_mask[:, None, None, :]) * -1e9
        out = torch.matmul(torch.softmax(scores, dim=-1), v) * g
        out = out.transpose(-3, -2).contiguous().view(*h.shape)
        return torch.sigmoid(self.out_gate(s)) * self.out_proj(out)


class _ConditionedTransitionBlock(nn.Module):
    """Exact mirror of EvolutionaryScale/transformers@ef32577 ConditionedTransitionBlock."""

    def __init__(
        self,
        d_model: int,
        d_cond: int,
        transition_multiplier: int = 2,
        *,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        hidden = transition_multiplier * d_model
        self.adaln = _AdaptiveLayerNorm(d_model, d_cond, eps=eps)
        self.output_gate = nn.Linear(d_cond, d_model, bias=True)
        nn.init.zeros_(self.output_gate.weight)
        nn.init.constant_(self.output_gate.bias, -2.0)
        self.lin_swish = nn.Linear(d_model, 2 * hidden, bias=False)
        self.lin_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        u, v = self.lin_swish(h).chunk(2, dim=-1)
        return torch.sigmoid(self.output_gate(s)) * self.lin_out(F.silu(u) * v)


class _BiohubDiffusionTransformer(nn.Module):
    """Exact mirror of EvolutionaryScale/transformers@ef32577 DiffusionTransformer."""

    def __init__(
        self,
        *,
        d_model: int = 32,
        d_pair: int = 16,
        num_heads: int = 4,
        num_blocks: int = 2,
        d_cond: int = 24,
        transition_multiplier: int = 2,
        pair_norm_bias: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.attn_blocks = nn.ModuleList(
            [
                _AttentionPairBias(
                    d_model=d_model,
                    d_pair=d_pair,
                    num_heads=num_heads,
                    d_cond=d_cond,
                    pair_norm_bias=pair_norm_bias,
                    eps=eps,
                )
                for _ in range(num_blocks)
            ]
        )
        self.transition_blocks = nn.ModuleList(
            [
                _ConditionedTransitionBlock(
                    d_model=d_model,
                    d_cond=d_cond,
                    transition_multiplier=transition_multiplier,
                    eps=eps,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        beta: float = 0.0,
        attention_mask: torch.Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        del beta, num_diffusion_samples
        intermediates: list[torch.Tensor] = []
        for attn, trans in zip(self.attn_blocks, self.transition_blocks):
            a = a + attn(a, s, z, attention_mask=attention_mask)
            a = a + trans(a, s)
            if return_intermediates:
                intermediates.append(a)
        return a, intermediates


def _make_dit(
    *,
    pair_norm_bias: bool = True,
    fill_bias: float = 0.375,
    num_blocks: int = 2,
) -> _BiohubDiffusionTransformer:
    torch.manual_seed(0)
    dit = _BiohubDiffusionTransformer(
        d_model=32,
        d_pair=16,
        num_heads=4,
        num_blocks=num_blocks,
        d_cond=24,
        transition_multiplier=2,
        pair_norm_bias=pair_norm_bias,
        eps=1e-5,
    )
    if pair_norm_bias:
        for i, blk in enumerate(dit.attn_blocks):
            blk.pair_norm.bias.data.fill_(fill_bias + 0.1 * i)
    return dit.eval().requires_grad_(False)


def test_detect_biohub_esmfold2_diff_transformer() -> None:
    from ariax_formers.torch.diffusion_adapters import detect_unified_diffusion_transformer
    from ariax_formers.torch.ops import NormKind

    dit = _make_dit(pair_norm_bias=True, num_blocks=2)
    spec = detect_unified_diffusion_transformer(dit)
    assert spec is not None
    assert spec.layout == "biohub_esmfold2"
    assert spec.returns_tuple is True
    assert spec.has_pair_norm_bias is True
    assert spec.precomputed_bias is False
    assert spec.has_q_bias is True
    assert spec.has_go_bias is False
    assert spec.n_blocks == 2
    assert spec.c_s == 32
    assert spec.c_z == 16
    assert spec.h_s == 4
    assert spec.d_s == 8
    assert spec.c_s_cond == 24
    assert spec.single_trans_hidden == 64
    assert spec.trans_factor == 2
    assert spec.norm_kind == int(NormKind.LAYER)
    assert spec.eps_norm == pytest.approx(1e-5)

    dit_nobias = _make_dit(pair_norm_bias=False, num_blocks=2)
    spec_nobias = detect_unified_diffusion_transformer(dit_nobias)
    assert spec_nobias is not None
    assert spec_nobias.layout == "biohub_esmfold2"
    assert spec_nobias.has_pair_norm_bias is False


def test_extract_biohub_esmfold2_diff_weights() -> None:
    from ariax_formers.torch.diffusion_adapters import (
        detect_unified_diffusion_transformer,
        extract_unified_diffusion_weights,
    )

    dit = _make_dit(pair_norm_bias=True, fill_bias=0.25, num_blocks=2)
    spec = detect_unified_diffusion_transformer(dit)
    assert spec is not None
    w = extract_unified_diffusion_weights(dit, spec)

    for i in range(spec.n_blocks):
        p = f"b{i}"
        ab = dit.attn_blocks[i]
        tb = dit.transition_blocks[i]

        assert torch.equal(w[f"{p}.apb.ln_z.w"], ab.pair_norm.weight)
        assert torch.equal(w[f"{p}.apb.ln_z.b"], ab.pair_norm.bias)
        assert torch.equal(w[f"{p}.apb.z.w"], ab.pair_bias_proj.weight)
        assert f"{p}.apb.z.b" not in w

        assert torch.equal(w[f"{p}.apb.q.w"], ab.q_proj.weight)
        assert torch.equal(w[f"{p}.apb.q.b"], ab.q_proj.bias)
        kw, vw = ab.kv_proj.weight.chunk(2, dim=0)
        assert torch.equal(w[f"{p}.apb.k.w"], kw)
        assert torch.equal(w[f"{p}.apb.v.w"], vw)
        assert torch.equal(w[f"{p}.apb.g.w"], ab.g_proj.weight)
        assert torch.equal(w[f"{p}.apb.o.w"], ab.out_proj.weight)
        assert torch.equal(w[f"{p}.apb.og.w"], ab.out_gate.weight)
        assert torch.equal(w[f"{p}.apb.og.b"], ab.out_gate.bias)

        assert torch.equal(w[f"{p}.apb.adaln.ln_s.w"], ab.adaln.s_scale)
        assert torch.equal(w[f"{p}.apb.adaln.gamma.w"], ab.adaln.s_gate.weight)
        assert torch.equal(w[f"{p}.apb.adaln.gamma.b"], ab.adaln.s_gate.bias)
        assert torch.equal(w[f"{p}.apb.adaln.beta.w"], ab.adaln.s_shift.weight)

        aw, bw = tb.lin_swish.weight.chunk(2, dim=0)
        assert torch.equal(w[f"{p}.ct.a.w"], aw)
        assert torch.equal(w[f"{p}.ct.b.w"], bw)
        assert torch.equal(w[f"{p}.ct.o.w"], tb.lin_out.weight)
        assert torch.equal(w[f"{p}.ct.og.w"], tb.output_gate.weight)
        assert torch.equal(w[f"{p}.ct.og.b"], tb.output_gate.bias)

        assert torch.equal(w[f"{p}.ct.adaln.ln_s.w"], tb.adaln.s_scale)
        assert torch.equal(w[f"{p}.ct.adaln.gamma.w"], tb.adaln.s_gate.weight)
        assert torch.equal(w[f"{p}.ct.adaln.gamma.b"], tb.adaln.s_gate.bias)
        assert torch.equal(w[f"{p}.ct.adaln.beta.w"], tb.adaln.s_shift.weight)


def test_esmfold2_diff_pair_norm_bias_zero_sync_and_precomp_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.plugins import boltz2 as b2_plugin
    from ariax_formers.plugins import esmfold2 as ef2_plugin
    from ariax_formers.torch.ops import OpFlag

    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5, num_blocks=2).to(dtype=torch.bfloat16)
    a = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    s = torch.randn(1, 5, 24, dtype=torch.bfloat16)
    z = torch.randn(1, 5, 5, 16, dtype=torch.bfloat16)

    # Part A: On CPU (no CUDA precomp v2), decline cleanly with ZERO GPU syncs (.item() / _is_nonzero_bias).
    def _forbid_sync(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("pair_norm.bias check must not trigger GPU sync or _is_nonzero_bias")

    monkeypatch.setattr(b2_plugin, "_is_nonzero_bias", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
    monkeypatch.setattr(ef2_plugin, "_has_diff_precompute_op", lambda: False)

    reset_dispatch_stats()
    with torch.no_grad():
        handled, _out = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {}
        )
    stats = get_dispatch_stats()
    declines = stats["declines"]
    assert handled is False
    assert any("pair_norm_bias_requires_precomp" in k for k in declines), declines
    assert not any("nonzero_pair_norm_bias" in k for k in declines), declines


def test_esmfold2_diff_pair_norm_bias_cuda_precomp_v2_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.plugins import boltz2 as b2_plugin
    from ariax_formers.plugins import esmfold2 as ef2_plugin
    from ariax_formers.torch.ops import OpFlag

    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5, num_blocks=2).to(dtype=torch.bfloat16)
    a = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    s = torch.randn(1, 5, 24, dtype=torch.bfloat16)
    z = torch.randn(1, 5, 5, 16, dtype=torch.bfloat16)

    def _forbid_sync(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("pair_norm.bias check must not trigger GPU sync or _is_nonzero_bias")

    seen_calls: list[dict[str, Any]] = []
    fake_proj_slab = torch.zeros(4, dtype=torch.uint8)
    fake_bias = torch.zeros(2, 4, 5, 5, dtype=torch.bfloat16)
    fake_stripped_slab = torch.zeros(4, dtype=torch.uint8)

    monkeypatch.setattr(b2_plugin, "_is_nonzero_bias", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
    monkeypatch.setattr(ef2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(ef2_plugin, "_get_workspace", lambda _dev: torch.zeros(1, dtype=torch.uint8))
    monkeypatch.setattr(
        ef2_plugin,
        "_get_or_build_diff_bias_proj_slab_v2",
        lambda *_args, **_kwargs: (fake_proj_slab, 3),  # AFM_PF_ZP_SCALE | AFM_PF_ZP_OFFSET
    )
    monkeypatch.setattr(
        ef2_plugin,
        "_try_diff_precompute_biases",
        lambda *_args, **_kwargs: (fake_bias,),
    )
    monkeypatch.setattr(
        b2_plugin,
        "_get_or_build_stripped_diff_precomp_slab",
        lambda *_args, **_kwargs: SimpleNamespace(slab=fake_stripped_slab),
    )
    monkeypatch.setattr(
        ef2_plugin,
        "_hoist_cache_get_or_compute",
        lambda _cache, _inst, _key, _z, compute_fn, **_kw: compute_fn(),
    )
    from ariax_formers.torch import ops as afm_ops

    monkeypatch.setattr(
        afm_ops,
        "pack_pairformer_slab",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should use stripped precomp slab")),
    )

    def _fake_diff_fwd(a_arg, _s_arg, z_arg, _mask, slab_arg, _ws, _mk, flags_arg, *_rest):
        seen_calls.append({"z": z_arg, "slab": slab_arg, "flags": int(flags_arg)})
        return a_arg.clone(), None

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _fake_diff_fwd)

    # Simulate a_in.is_cuda=True strictly to exercise the CUDA precomp-v2 hoist path on CPU.
    try:
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    except TypeError:
        pytest.skip("torch.Tensor.is_cuda is immutable in this PyTorch build")

    reset_dispatch_stats()
    with torch.no_grad():
        handled_v2, out_v2 = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {}
        )
    declines = get_dispatch_stats()["declines"]
    assert handled_v2 is True, declines
    assert isinstance(out_v2, tuple) and out_v2[1] == []
    assert out_v2[0].shape == a.shape
    assert len(seen_calls) == 1
    assert seen_calls[0]["slab"] is fake_stripped_slab
    assert seen_calls[0]["z"] is fake_bias
    assert seen_calls[0]["flags"] & int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)


def test_run_esmfold2_esmc_combine_forwards_seqlen_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.plugins import esmc as esmc_plugin
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    calls: list[dict[str, Any]] = []
    hiddens = torch.randn(3, 1, 4, 16)
    cw = torch.tensor([0.2, 0.3, 0.5])
    ref = (hiddens * cw.reshape(-1, 1, 1, 1)).sum(dim=0)
    raise_streaming = {"flag": False}

    def _fake_stack(
        _x,
        _sid,
        _slab,
        _spec,
        *,
        collect_all,
        save_for_bwd,
        x_out_is_fp32,
        combine_weights=None,
        combine_out_is_fp32=True,
        seqlen_offset=0,
    ):
        calls.append(
            {
                "collect_all": collect_all,
                "save_for_bwd": save_for_bwd,
                "has_cw": combine_weights is not None,
                "x_out_is_fp32": x_out_is_fp32,
                "combine_out_is_fp32": combine_out_is_fp32,
                "seqlen_offset": seqlen_offset,
            }
        )
        if combine_weights is not None:
            if raise_streaming["flag"]:
                raise RuntimeError("streaming unavailable")
            return hiddens[-1], ref
        return hiddens[-1], hiddens

    monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", _fake_stack)

    # 1. Streaming-combine path with explicit seqlen_offset=17
    _x1, c1 = ef2_plugin._run_esmfold2_esmc_combine(
        hiddens[0], None, torch.zeros(1), object(), cw, save_for_bwd=False, seqlen_offset=17
    )
    assert calls[-1]["collect_all"] is False
    assert calls[-1]["has_cw"] is True
    assert calls[-1]["seqlen_offset"] == 17
    assert torch.allclose(c1, ref)

    # 2. Fallback collect_all=True path when save_for_bwd=True
    _x2, c2 = ef2_plugin._run_esmfold2_esmc_combine(
        hiddens[0], None, torch.zeros(1), object(), cw, save_for_bwd=True, seqlen_offset=17
    )
    assert calls[-1]["collect_all"] is True
    assert calls[-1]["has_cw"] is False
    assert calls[-1]["seqlen_offset"] == 17
    assert torch.allclose(c2, ref, atol=1e-5)

    # 3. Fallback collect_all=True path when streaming raises RuntimeError
    calls.clear()
    raise_streaming["flag"] = True
    _x3, c3 = ef2_plugin._run_esmfold2_esmc_combine(
        hiddens[0], None, torch.zeros(1), object(), cw, save_for_bwd=False, seqlen_offset=17
    )
    assert len(calls) == 2
    assert calls[0]["collect_all"] is False and calls[0]["seqlen_offset"] == 17
    assert calls[1]["collect_all"] is True and calls[1]["seqlen_offset"] == 17
    assert torch.allclose(c3, ref, atol=1e-5)


def test_detect_biohub_esmfold2_diff_rejects_mismatched_blocks() -> None:
    from ariax_formers.torch.diffusion_adapters import detect_unified_diffusion_transformer

    # Mismatched c_z on block 1
    dit_cz = _make_dit(pair_norm_bias=True, num_blocks=2)
    dit_cz.attn_blocks[1].pair_norm = nn.LayerNorm(12, eps=1e-5)
    dit_cz.attn_blocks[1].pair_bias_proj = nn.Linear(12, 4, bias=False)
    assert detect_unified_diffusion_transformer(dit_cz) is None

    # Mismatched adaln.eps on block 1
    dit_eps = _make_dit(pair_norm_bias=True, num_blocks=2)
    dit_eps.attn_blocks[1].adaln.eps = 1e-6
    assert detect_unified_diffusion_transformer(dit_eps) is None

    # Mismatched pair_norm.eps on block 1
    dit_zeps = _make_dit(pair_norm_bias=True, num_blocks=2)
    dit_zeps.attn_blocks[1].pair_norm.eps = 1e-6
    assert detect_unified_diffusion_transformer(dit_zeps) is None

    # Unsupported s_shift bias
    dit_sb = _make_dit(pair_norm_bias=True, num_blocks=2)
    dit_sb.attn_blocks[0].adaln.s_shift = nn.Linear(24, 32, bias=True)
    assert detect_unified_diffusion_transformer(dit_sb) is None


def test_esmfold2_diff_num_diffusion_samples_raw_biohub() -> None:
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    dit = _make_dit(pair_norm_bias=False, num_blocks=2)
    a4 = torch.randn(4, 5, 32)
    s = torch.randn(1, 5, 24)
    z = torch.randn(1, 5, 5, 16)

    reset_dispatch_stats()
    with torch.no_grad():
        handled_bad, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a4, s, z), {"num_diffusion_samples": 2}
        )
    declines = get_dispatch_stats()["declines"]
    assert handled_bad is False
    assert any("num_diffusion_samples_mismatch" in k for k in declines), declines

    reset_dispatch_stats()
    with torch.no_grad():
        ref_out, ref_inter = dit(a4[:2], s, z, num_diffusion_samples=2)
        handled_ok, out_ok = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a4[:2], s, z), {"num_diffusion_samples": 2}
        )
    assert handled_ok is True, get_dispatch_stats()["declines"]
    assert isinstance(out_ok, tuple) and out_ok[1] == ref_inter
    assert torch.allclose(out_ok[0], ref_out, atol=1e-4, rtol=1e-4)


def test_detect_biohub_esmfold2_diff_rejects_s_shift_bias_even_zero() -> None:
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    dit_attn = _make_dit(pair_norm_bias=False, num_blocks=2)
    dit_attn.attn_blocks[0].adaln.s_shift = nn.Linear(24, 32, bias=True)
    nn.init.zeros_(dit_attn.attn_blocks[0].adaln.s_shift.bias)
    assert ef2_plugin._detect_biohub_esmfold2_diff(dit_attn) is None

    dit_trans = _make_dit(pair_norm_bias=False, num_blocks=2)
    dit_trans.transition_blocks[1].adaln.s_shift = nn.Linear(24, 32, bias=True)
    nn.init.zeros_(dit_trans.transition_blocks[1].adaln.s_shift.bias)
    assert ef2_plugin._detect_biohub_esmfold2_diff(dit_trans) is None


def test_esmfold2_diff_cpu_attention_mask_validation() -> None:
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    dit = _make_dit(pair_norm_bias=False, num_blocks=2)
    a = torch.randn(1, 5, 32)
    s = torch.randn(1, 5, 24)
    z = torch.randn(1, 5, 5, 16)

    frac_mask = torch.tensor([[1.0, 1.0, 0.25, 0.0, 0.0]])
    reset_dispatch_stats()
    with torch.no_grad():
        handled_frac, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": frac_mask}
        )
    assert handled_frac is False
    assert any("non_binary_seq_mask" in k for k in get_dispatch_stats()["declines"])

    zero_mask = torch.zeros(1, 5)
    reset_dispatch_stats()
    with torch.no_grad():
        handled_zero, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": zero_mask}
        )
    assert handled_zero is False
    assert any("all_zero_seq_mask" in k for k in get_dispatch_stats()["declines"])

    zero_bool = torch.zeros(1, 5, dtype=torch.bool)
    reset_dispatch_stats()
    with torch.no_grad():
        handled_zb, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": zero_bool}, _invoke_fallback=False
        )
    assert handled_zb is False
    assert any("all_zero_seq_mask" in k for k in get_dispatch_stats()["declines"])

    bad_dtype_mask = torch.ones(1, 5, dtype=torch.complex64)
    reset_dispatch_stats()
    with torch.no_grad():
        handled_dt, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": bad_dtype_mask}, _invoke_fallback=False
        )
    assert handled_dt is False
    assert any("unsupported_seq_mask_dtype" in k for k in get_dispatch_stats()["declines"])

    pad_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    reset_dispatch_stats()
    with torch.no_grad():
        ref_out, _ = dit(a, s, z, attention_mask=pad_mask)
        handled_pad, out_pad = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": pad_mask}
        )
    assert handled_pad is True, get_dispatch_stats()["declines"]
    assert torch.allclose(out_pad[0], ref_out, atol=1e-4, rtol=1e-4)

    pad_bool = torch.tensor([[True, True, True, False, False]])
    reset_dispatch_stats()
    with torch.no_grad():
        handled_pb, out_pb = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": pad_bool}
        )
    assert handled_pb is True, get_dispatch_stats()["declines"]
    assert torch.allclose(out_pb[0], ref_out, atol=1e-4, rtol=1e-4)


def test_detect_biohub_esmfold2_diff_rejects_backend_and_scale_mismatch() -> None:
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    dit_cueq = _make_dit(pair_norm_bias=False, num_blocks=2)
    dit_cueq.attn_blocks[0]._kernel_backend = "cuequivariance"
    assert ef2_plugin._detect_biohub_esmfold2_diff(dit_cueq) is None

    dit_fused = _make_dit(pair_norm_bias=False, num_blocks=2)
    dit_fused.attn_blocks[0]._kernel_backend = "fused"
    assert ef2_plugin._detect_biohub_esmfold2_diff(dit_fused) is not None

    dit_scale = _make_dit(pair_norm_bias=False, num_blocks=2)
    dit_scale.attn_blocks[0].scale = 0.5
    assert ef2_plugin._detect_biohub_esmfold2_diff(dit_scale) is None

    dit_bool_scale = _make_dit(pair_norm_bias=False, num_blocks=2)
    dit_bool_scale.attn_blocks[0].scale = True
    assert ef2_plugin._detect_biohub_esmfold2_diff(dit_bool_scale) is not None


def test_ef2_beta_non_cpu_no_sync_and_explicit_beta_none_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    class _FakeMpsScalar(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> "_FakeMpsScalar":
            return torch.Tensor._make_subclass(cls, data, False)

        @property
        def device(self) -> Any:
            return SimpleNamespace(type="mps")

        def item(self) -> float:
            raise AssertionError("_is_zero_ef2_beta must not call .item() on non-CPU tensors")

    assert ef2_plugin._is_zero_ef2_beta(torch.tensor(0.0)) is True
    assert ef2_plugin._is_zero_ef2_beta(torch.tensor(0.25)) is False
    assert ef2_plugin._is_zero_ef2_beta(_FakeMpsScalar(torch.tensor(0.0))) is False

    dit = _make_dit(pair_norm_bias=False, num_blocks=2)
    a = torch.randn(1, 5, 32)
    s = torch.randn(1, 5, 24)
    z = torch.randn(1, 5, 5, 16)

    reset_dispatch_stats()
    with torch.no_grad():
        handled, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"beta": None}
        )
    declines = get_dispatch_stats()["declines"]
    assert handled is False
    assert any("unsupported_beta_none" in k for k in declines), declines


def test_esmfold2_diff_capture_and_nonempty_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.plugins import esmfold2 as ef2_plugin
    from ariax_formers.torch import weight_cache

    dit = _make_dit(pair_norm_bias=False, num_blocks=2)
    a = torch.randn(1, 5, 32)
    s = torch.randn(1, 5, 24)
    z = torch.randn(1, 5, 5, 16)
    untagged_mask = torch.ones(1, 5, dtype=torch.bool)

    monkeypatch.setattr(weight_cache, "is_in_graph_capture", lambda: True)
    reset_dispatch_stats()
    with torch.no_grad():
        handled, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dit, type(dit).forward, (a, s, z), {"attention_mask": untagged_mask}, _invoke_fallback=False
        )
    assert handled is False
    assert any("unclassified_mask_during_capture" in k for k in get_dispatch_stats()["declines"])

    # Verify versioned non-empty cache calls .item() once and serves cache hits without sync.
    calls = {"n": 0}
    orig_item = torch.Tensor.item

    def _counting_item(self: torch.Tensor) -> Any:
        calls["n"] += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    pad_t = torch.tensor([[True, False, True, False, False]])
    assert ef2_plugin._ef2_cached_gpu_mask_non_empty(pad_t) is True
    assert calls["n"] == 1
    assert ef2_plugin._ef2_cached_gpu_mask_non_empty(pad_t) is True
    assert calls["n"] == 1

    with torch.inference_mode():
        inf_t = torch.tensor([[True, False, False, False, False]])
    assert ef2_plugin._ef2_cached_gpu_mask_non_empty(inf_t) is None
    assert calls["n"] == 1


def test_esmfold2_patch_module_upgrades_auto_pth_to_explicit() -> None:
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache
    from ariax_formers.core.patch_manager import (
        PATCH_SOURCE_AUTO_PTH,
        PATCH_SOURCE_EXPLICIT,
        get_instance_patch_source,
        patch_source_scope,
    )
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    class _SwiGLUMLP(nn.Module):
        def __init__(self, c_z: int = 256, hidden: int = 1024) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(c_z, 2 * hidden, bias=False)
            self.down_proj = nn.Linear(hidden, c_z, bias=False)

    class _Trans(nn.Module):
        def __init__(self, c_z: int = 256, hidden: int = 1024) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c_z)
            self.mlp = _SwiGLUMLP(c_z, hidden)

    class _TriMul(nn.Module):
        def __init__(self, c_z: int = 256, mid: int = 128) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c_z)
            self.proj_out = nn.Linear(mid, c_z, bias=False)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _TriMul()
            self.tri_mul_in = _TriMul()
            self.transition_z = _Trans()

    class _Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block()])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            return z

    trunk = _Trunk().eval()
    try:
        with patch_source_scope(PATCH_SOURCE_AUTO_PTH):
            res_auto = ef2_plugin.patch_module(trunk)
            assert res_auto.active is True
            with ef2_plugin._STATE_LOCK:
                ef2_plugin._AUTO_PATCHED_INSTANCES.add(trunk)
        assert get_instance_patch_source(trunk, "forward") == PATCH_SOURCE_AUTO_PTH

        res_exp = ef2_plugin.patch_module(trunk, cache=TorchWeightSlabCache(), enable_frozen_bwd=False)
        assert res_exp.active is True
        assert res_exp.reason == "patched_custom"
        assert get_instance_patch_source(trunk, "forward") == PATCH_SOURCE_EXPLICIT
        assert trunk not in ef2_plugin._AUTO_PATCHED_INSTANCES
        ef2_plugin.PLUGIN.unpatch()
        assert get_instance_patch_source(trunk, "forward") == PATCH_SOURCE_EXPLICIT
    finally:
        ef2_plugin.unpatch_module(trunk)
