# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU regression tests for Wave 12 Polish Track P2 fixes."""
from __future__ import annotations

import gc
import inspect
import sys
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import importlib

from ariax_formers.core import contract as afm_contract
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_pipe
from ariax_formers.plugins import mpnn as mpnn_plugin
from ariax_formers.torch import diffusion_graph as dg_mod
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _freeze(mod: nn.Module) -> nn.Module:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


# ---------------------------------------------------------------------------
# 1. Boltz-2 diffusion_transformer direct op call & enable_efficient_fusion
# ---------------------------------------------------------------------------


class _FakeAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int) -> None:
        super().__init__()
        self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False)
        self.layernorm_s = nn.LayerNorm(c_s, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_s_nobias = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_n = self.layernorm_s(s)
        return self.layernorm_a(a) * torch.sigmoid(self.linear_s(s_n)) + self.linear_s_nobias(s_n)


class _FakeDiffAttn(nn.Module):
    def __init__(self, c_a: int, c_z: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.c_head = c_a // n_heads
        self.proj_z = nn.Sequential(nn.LayerNorm(c_z, bias=False), nn.Linear(c_z, n_heads, bias=False))
        self.proj_q = nn.Linear(c_a, c_a, bias=True)
        self.proj_k = nn.Linear(c_a, c_a, bias=False)
        self.proj_v = nn.Linear(c_a, c_a, bias=False)
        self.proj_g = nn.Linear(c_a, c_a, bias=False)
        self.proj_o = nn.Linear(c_a, c_a, bias=False)

    def forward(self, a: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, l, _ = a.shape
        q = self.proj_q(a).view(b, l, self.n_heads, self.c_head).transpose(1, 2)
        k = self.proj_k(a).view(b, l, self.n_heads, self.c_head).transpose(1, 2)
        v = self.proj_v(a).view(b, l, self.n_heads, self.c_head).transpose(1, 2)
        g = torch.sigmoid(self.proj_g(a))
        if z.ndim == 3:
            z = z.unsqueeze(0)
        bias = self.proj_z(z).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.c_head ** -0.5) + bias
        if mask is not None:
            m = mask if mask.ndim == 2 else mask.unsqueeze(0)
            scores = scores + (1.0 - m[:, None, None, :]) * (-1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, l, -1)
        return self.proj_o(out * g)


class _FakeDiffTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, factor: int = 2) -> None:
        super().__init__()
        self.adaln = _FakeAdaLN(c_a, c_s)
        self.norm = nn.LayerNorm(c_a, elementwise_affine=False)
        hidden = c_a * factor
        self.fc1 = nn.Linear(c_a, hidden, bias=False)
        self.fc2 = nn.Linear(c_a, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, c_a, bias=False)
        self.output_projection_linear = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        out = self.fc3(F.silu(self.fc1(h)) * self.fc2(h))
        return out * torch.sigmoid(self.output_projection_linear(s))


class _FakeDiffBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
        super().__init__()
        self.attention = _FakeDiffAttn(c_a, c_z, n_heads)
        self.attention.adaln = _FakeAdaLN(c_a, c_s)
        self.attention.output_projection_linear = nn.Linear(c_s, c_a, bias=True)
        self.transition = _FakeDiffTrans(c_a, c_s, factor=2)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a = a + self.attention(self.attention.adaln(a, s), z, mask) * torch.sigmoid(
            self.attention.output_projection_linear(s)
        )
        return a + self.transition(a, s)


class _FakeDiffTransformer(nn.Module):
    def __init__(self, c_a: int = 128, c_s: int = 128, c_z: int = 64, n_heads: int = 4, n_blocks: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_FakeDiffBlock(c_a, c_s, c_z, n_heads) for _ in range(n_blocks)])

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        chunk_size: int | None = None,
        inplace_safe: bool = False,
        enable_efficient_fusion: bool = False,
        extra_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (chunk_size, inplace_safe)
        z_eff = z
        if enable_efficient_fusion:
            if z_eff.ndim == 3:
                z_eff = z_eff.permute(1, 2, 0).contiguous()
            elif z_eff.ndim == 4:
                z_eff = z_eff.permute(0, 2, 3, 1).contiguous()
        for blk in self.layers:
            if extra_attn_bias is not None:
                b, l, _ = a.shape
                attn = blk.attention
                h_a = attn.adaln(a, s)
                q = attn.proj_q(h_a).view(b, l, attn.n_heads, attn.c_head).transpose(1, 2)
                k = attn.proj_k(h_a).view(b, l, attn.n_heads, attn.c_head).transpose(1, 2)
                v = attn.proj_v(h_a).view(b, l, attn.n_heads, attn.c_head).transpose(1, 2)
                g = torch.sigmoid(attn.proj_g(h_a))
                zb = z_eff.unsqueeze(0) if z_eff.ndim == 3 else z_eff
                bias = attn.proj_z(zb).permute(0, 3, 1, 2)
                ex = extra_attn_bias
                if ex.ndim == 2:
                    ex = ex.view(1, 1, l, l)
                elif ex.ndim == 3:
                    ex = ex.unsqueeze(0)
                scores = torch.matmul(q, k.transpose(-2, -1)) * (attn.c_head ** -0.5) + bias + ex
                if mask is not None:
                    m = mask if mask.ndim == 2 else mask.unsqueeze(0)
                    scores = scores + (1.0 - m[:, None, None, :]) * (-1e9)
                out = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape(b, l, -1)
                a = a + attn.proj_o(out * g) * torch.sigmoid(attn.output_projection_linear(s))
                a = a + blk.transition(a, s)
            else:
                a = blk(a, s, z_eff, mask)
        return a


def test_boltz2_diff_transformer_bypasses_graph_runner_and_permutes_efficient_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    mod = _freeze(_FakeDiffTransformer(c_a=128, c_s=128, c_z=64, n_heads=4, n_blocks=1))
    a = torch.randn(1, 8, 128) * 0.1
    s = torch.randn(1, 8, 128) * 0.1
    z_cl = torch.randn(1, 8, 8, 64) * 0.1
    z_cf = z_cl.permute(0, 3, 1, 2).contiguous()

    with torch.no_grad():
        ref = mod(a, s, z_cf, enable_efficient_fusion=True)

    # Confirm the wrapper calls diff_transformer_fwd directly without _get_diff_graph_runner.
    assert "runner.run_step(" not in inspect.getsource(b2_plugin.patch_diffusion_transformer_module)

    runner_calls = 0

    def _forbidden_runner(*_a: Any, **_kw: Any) -> Any:
        nonlocal runner_calls
        runner_calls += 1
        raise AssertionError("_get_diff_graph_runner must not be called for single diff_transformer_fwd op")

    monkeypatch.setattr(b2_plugin, "_get_diff_graph_runner", _forbidden_runner)
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 0)
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: False)

    orig_reg: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
    res = b2_plugin.patch_diffusion_transformer_module(
        mod, plugin_name="boltz2_test", orig_registry=orig_reg, cache=TorchWeightSlabCache()
    )
    assert res.active is True
    try:
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            got_4d = mod(a, s, z_cf, enable_efficient_fusion=True, chunk_size=16, inplace_safe=True)
            got_3d = mod(a, s, z_cf[0], enable_efficient_fusion=True)
        assert runner_calls == 0
        assert torch.allclose(got_4d, ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_3d, ref, atol=1e-4, rtol=1e-4)
        st = afm_contract.get_dispatch_stats()["by_plugin"]["boltz2_test"]
        assert st["dispatches"].get("diff_transformer_fwd:cpu", 0) == 2
    finally:
        b2_plugin.unpatch_instance_method(mod, "forward", "boltz2_test")


# ---------------------------------------------------------------------------
# 2. Protein-Hunter MPNN patch_module API & Run-0 -> GC -> Run-1 graph lifecycle
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# 3. OpenDDE-v2 / Protenix convert.py fixes
# ---------------------------------------------------------------------------


def test_convert_diffusion_contract_slicing_and_d36() -> None:
    assert 36 in afm_convert._SUPPORTED_DIFF_DS

    # _slice_verify_inputs crops extra_attn_bias for pairformer (OpenDDE structural_token_refiner 455 -> 64)
    pf_in = {
        "s": torch.randn(1, 455, 64),
        "z": torch.randn(1, 455, 455, 128),
        "pair_mask": torch.ones(1, 455, 455),
        "extra_attn_bias": torch.randn(1, 2, 455, 455),
    }
    pf_sliced, pf_was = afm_convert._slice_verify_inputs("pairformer", pf_in)
    assert pf_was is True
    assert tuple(pf_sliced["s"].shape) == (1, 64, 64)
    assert tuple(pf_sliced["z"].shape) == (1, 64, 64, 128)
    assert tuple(pf_sliced["extra_attn_bias"].shape) == (1, 2, 64, 64)

    # _slice_verify_inputs crops channels-first z_bias & extra_attn_bias for diffusion (enable_efficient_fusion=True)
    diff_in = {
        "a": torch.randn(1, 455, 128),
        "s_cond": torch.randn(1, 455, 128),
        "z_bias": torch.randn(1, 64, 455, 455),
        "extra_attn_bias": torch.randn(1, 4, 455, 455),
        "_enable_efficient_fusion": True,
    }
    diff_sliced, diff_was = afm_convert._slice_verify_inputs("diffusion", diff_in, precomp_bias=False)
    assert diff_was is True
    assert tuple(diff_sliced["z_bias"].shape) == (1, 64, 64, 64)
    assert tuple(diff_sliced["extra_attn_bias"].shape) == (1, 4, 64, 64)

    # 2D atom_transformer input is accepted by _parse_call_inputs
    def _atom_fwd(q: torch.Tensor, c: torch.Tensor, p: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return q

    parsed = afm_convert._parse_call_inputs(
        "atom_transformer",
        inspect.signature(_atom_fwd),
        (torch.randn(16, 128), torch.randn(16, 128), torch.randn(16, 16, 16)),
        {},
    )
    assert parsed is not None and parsed[0] == "atom_transformer" and parsed[1]["a"].ndim == 2


def test_convert_diffusion_efficient_fusion_and_extra_attn_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    _DTCls = type("DiffusionTransformer", (_FakeDiffTransformer,), {"__module__": "protenix.model.modules.transformer"})
    mod = _freeze(_DTCls(c_a=128, c_s=128, c_z=64, n_heads=4, n_blocks=1))
    a = torch.randn(1, 8, 128) * 0.1
    s = torch.randn(1, 8, 128) * 0.1
    z_cf = torch.randn(1, 64, 8, 8) * 0.1
    eb = torch.randn(1, 4, 8, 8) * 0.05

    with torch.no_grad():
        ref_cf = mod(a, s, z_cf, chunk_size=16, inplace_safe=True, enable_efficient_fusion=True)
        ref_eb = mod(a, s, z_cf, enable_efficient_fusion=True, extra_attn_bias=eb)

    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    try:
        with torch.no_grad():
            got_cf = mod(a, s, z_cf, chunk_size=16, inplace_safe=True, enable_efficient_fusion=True)
            got_eb = mod(a, s, z_cf, enable_efficient_fusion=True, extra_attn_bias=eb)
        assert torch.allclose(got_cf, ref_cf, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_eb, ref_eb, atol=1e-4, rtol=1e-4)
        st = afm_convert.conversion_stats(mod)
        assert st["native_hits"] >= 2 and st["fallback_hits"] == 0

        # Fail open cleanly (never silently drop extra_attn_bias) if precompute op unavailable.
        monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: False)
        with torch.no_grad():
            got_eb_fb = mod(a, s, z_cf, enable_efficient_fusion=True, extra_attn_bias=eb)
        assert torch.allclose(got_eb_fb, ref_eb, atol=1e-5)
        assert afm_convert.conversion_stats(mod)["fallback_hits"] == 1
    finally:
        afm_convert.unconvert(mod)


# ---------------------------------------------------------------------------
# 4. ESMC hf_esmc_model zero-copy slab views & ESMFold2 diff contract
# ---------------------------------------------------------------------------


class _FakeHfEsmcAttn(nn.Module):
    def __init__(self, d: int = 64, head_dim: int = 64) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = nn.LayerNorm(d, elementwise_affine=True, bias=False)
        self.k_norm = nn.LayerNorm(d, elementwise_affine=True, bias=False)


class _FakeHfEsmcMlp(nn.Module):
    def __init__(self, d: int = 64, ff: int = 64) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)


class _FakeHfEsmcLayer(nn.Module):
    def __init__(self, d: int = 64, ff: int = 64) -> None:
        super().__init__()
        self.self_attn = _FakeHfEsmcAttn(d, 64)
        self.mlp = _FakeHfEsmcMlp(d, ff)
        self.input_layernorm = nn.LayerNorm(d, bias=True)
        self.post_attention_layernorm = nn.LayerNorm(d, bias=True)


class _FakeHfEsmcModel(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, d)
        self.layers = nn.ModuleList([_FakeHfEsmcLayer(d, ff) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        for blk in self.layers:
            for lin in (
                blk.self_attn.q_proj,
                blk.self_attn.k_proj,
                blk.self_attn.v_proj,
                blk.self_attn.o_proj,
                blk.mlp.gate_proj,
                blk.mlp.up_proj,
                blk.mlp.down_proj,
            ):
                lin.weight.data = lin.weight.data.to(torch.bfloat16)


def _alloc_aligned_uint8(nbytes: int) -> torch.Tensor:
    raw = torch.zeros(nbytes + 256, dtype=torch.uint8)
    rem = int(raw.data_ptr()) % 256
    start = 0 if rem == 0 else (256 - rem)
    return raw.narrow(0, start, nbytes)


def test_hf_esmc_zero_copy_slab_views_cache_hit_and_rematerialize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    mod = _freeze(_FakeHfEsmcModel(n_layers=2, d=64, ff=64))
    spec = esmc_plugin._detect_hf_esmc_model(mod)
    assert spec is not None and spec.kind == "hf_esmc_model"

    orig_q0 = mod.layers[0].self_attn.q_proj.weight.detach().clone()
    orig_g1 = mod.layers[1].mlp.gate_proj.weight.detach().clone()
    orig_ln0 = mod.layers[0].input_layernorm.weight.detach().clone()

    pack_calls = 0

    def _fake_pack_esmc_slab(layers: list[dict[str, Any]], **kw: Any) -> torch.Tensor:
        nonlocal pack_calls
        pack_calls += 1
        d = int(kw["d_model"])
        ff = int(kw["ff_hidden"])
        offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
            d,
            ff,
            n_layers=len(layers),
            n_heads=int(kw["n_heads"]),
            attn_ln_has_bias=bool(kw["attn_ln_has_bias"]),
            ffn_ln_has_bias=bool(kw["ffn_ln_has_bias"]),
            act_is_gelu=False,
            no_qk_ln=False,
            has_proj_bias=False,
        )
        slab = _alloc_aligned_uint8(int(offs["data_offset"]) + len(layers) * int(offs["block_stride_bytes"]))
        for i, ld in enumerate(layers):
            base = int(offs["data_offset"]) + i * int(offs["block_stride_bytes"])
            for field, dt in (
                ("w_qkv", torch.bfloat16),
                ("w_o", torch.bfloat16),
                ("w_12", torch.bfloat16),
                ("w_3", torch.bfloat16),
                ("attn_ln_w", torch.float32),
                ("attn_ln_b", torch.float32),
                ("q_ln_w", torch.float32),
                ("k_ln_w", torch.float32),
                ("ffn_ln_w", torch.float32),
                ("ffn_ln_b", torch.float32),
            ):
                t = ld.get(field)
                if t is None or int(offs.get(field, -1)) < 0:
                    continue
                tb = t.to(dtype=dt).contiguous().view(torch.uint8).reshape(-1)
                slab.narrow(0, base + int(offs[field]), tb.numel()).copy_(tb)
        return slab

    monkeypatch.setattr(torch_ops, "pack_esmc_slab", _fake_pack_esmc_slab)
    monkeypatch.delenv("AFM_ZERO_COPY_SLAB_VIEWS", raising=False)

    p1 = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, torch.device("cpu"))
    assert p1[0] is not None and p1[1] == "ok"
    slab = p1[0][0]
    slab_sptr = int(slab.untyped_storage().data_ptr())
    assert int(mod.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr()) == slab_sptr
    assert int(mod.layers[1].mlp.gate_proj.weight.untyped_storage().data_ptr()) == slab_sptr
    assert int(mod.layers[0].input_layernorm.weight.untyped_storage().data_ptr()) == slab_sptr
    assert torch.equal(mod.layers[0].self_attn.q_proj.weight, orig_q0)
    assert torch.equal(mod.layers[1].mlp.gate_proj.weight, orig_g1)
    assert torch.equal(mod.layers[0].input_layernorm.weight, orig_ln0)

    # Second call MUST hit _SLAB_CACHE via post-bind token (zero duplicate pack!).
    p2 = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, torch.device("cpu"))
    assert p2[0] is not None and pack_calls == 1

    # load_state_dict pre-hook rematerializes backing and clears esmc._SLAB_CACHE.
    mod.load_state_dict(mod.state_dict())
    assert int(mod.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr()) != slab_sptr
    assert mod not in esmc_plugin._SLAB_CACHE

    # Fail-open: trainable parameter must NOT bind slab views.
    mod_rg = _FakeHfEsmcModel(n_layers=2, d=64, ff=64).eval()
    orig_ptr = int(mod_rg.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr())
    spec_rg = esmc_plugin._detect_hf_esmc_model(mod_rg)
    assert spec_rg is not None
    p_rg = esmc_plugin._get_or_pack_slab_with_reason(mod_rg, spec_rg, torch.device("cpu"))
    assert p_rg[0] is not None
    assert int(mod_rg.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr()) == orig_ptr

    # unpatch_module rematerializes slab-backed weights.
    res = esmc_plugin.patch_module(mod)
    assert res.active is True
    _ = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, torch.device("cpu"))
    assert hasattr(mod, "_afm_esmfold2_slab_backing")
    esmc_plugin.unpatch_module(mod)
    assert not hasattr(mod, "_afm_esmfold2_slab_backing")
    assert torch.equal(mod.layers[0].self_attn.q_proj.weight, orig_q0)


def test_esmfold2_diff_contract_aliases_and_detailed_decline_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _biohub_fwd(
        self: Any,
        single_repr: torch.Tensor,
        single_conditioning: torch.Tensor,
        attention_bias: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        output_attentions: bool = False,
        return_dict: bool = False,
        chunk_size: int | None = None,
        inplace_safe: bool = False,
        enable_efficient_fusion: bool = False,
        multiplicity: int = 1,
    ) -> torch.Tensor:
        _ = (self, single_conditioning, attention_bias, token_mask, output_attentions, return_dict, chunk_size, inplace_safe, enable_efficient_fusion, multiplicity)
        return single_repr

    dummy = nn.Module().eval()
    bound, reason = afm_contract.bind_strict_reason(
        _biohub_fwd,
        dummy,
        (torch.zeros(1, 4, 16), torch.zeros(1, 4, 16), torch.zeros(1, 2, 4, 4), torch.ones(1, 4)),
        {
            "output_attentions": False,
            "return_dict": False,
            "chunk_size": 32,
            "inplace_safe": True,
            "enable_efficient_fusion": True,
            "multiplicity": 2,
        },
        contract=ef2_pipe._EF2_DIFF_TRANSFORMER_CONTRACT,
    )
    assert bound is not None, reason
    assert set(bound.values.keys()) == {"a", "s_cond", "z_bias", "seq_mask"}

    # _dispatch_esmfold2_diff_call reports detailed contract_mismatch:<reason>
    def _biohub_fwd_extra(
        self: Any,
        single_repr: torch.Tensor,
        single_conditioning: torch.Tensor,
        attention_bias: torch.Tensor,
        **extra: Any,
    ) -> torch.Tensor:
        _ = (self, single_conditioning, attention_bias, extra)
        return single_repr

    monkeypatch.setattr(ef2_pipe, "detect_esmfold2_diff_module", lambda _m: types.SimpleNamespace(precomputed_bias=False))
    afm_contract.reset_dispatch_stats()
    handled, _out = ef2_pipe._dispatch_esmfold2_diff_call(
        dummy,
        _biohub_fwd_extra,
        (torch.zeros(1, 4, 16), torch.zeros(1, 4, 16), torch.zeros(1, 2, 4, 4)),
        {"unexpected_flag": 123},
        plugin_name="esmfold2_test",
    )
    assert handled is False
    declines = afm_contract.get_dispatch_stats()["by_plugin"]["esmfold2_test"]["declines"]
    assert any(k.startswith("diff_transformer:contract_mismatch:") for k in declines)


# ---------------------------------------------------------------------------
# 5. BoltzGen FP32 ConditionedTransitionBlock auto-routing in AFM_PRECISION=exact
# ---------------------------------------------------------------------------


class _FakeBgCondTrans(nn.Module):
    def __init__(self, d: int = 32, h: int = 64) -> None:
        super().__init__()
        self.adaln = types.SimpleNamespace()
        self.a_to_b = nn.Linear(d, h, bias=False)
        self.b_to_a = nn.Linear(h, d, bias=False)
        self.swish_gate = nn.Sequential(nn.Linear(d, 2 * h, bias=False), nn.SiLU())
        self.output_projection = nn.Sequential(nn.Linear(d, d, bias=True), nn.Sigmoid())
        self.norm_a = nn.LayerNorm(d, elementwise_affine=False)
        self.norm_s = nn.LayerNorm(d)
        self.scale_s = nn.Linear(d, d, bias=True)
        self.bias_s = nn.Linear(d, d, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return a + s


def test_boltzgen_cond_trans_auto_routes_fp32_in_exact_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _freeze(_FakeBgCondTrans(d=32, h=64))
    a = torch.randn(1, 4, 32, dtype=torch.float32)
    s = torch.randn(1, 4, 32, dtype=torch.float32)

    calls: list[str] = []

    def _fake_f32_op(a_in: torch.Tensor, *_args: Any) -> torch.Tensor:
        calls.append("f32")
        return a_in + 1.0

    def _fake_bf16_op(a_in: torch.Tensor, *_args: Any) -> torch.Tensor:
        calls.append("bf16")
        return a_in + 2.0

    monkeypatch.setattr(bg_plugin, "_is_exact_boltzgen_cond_trans", lambda _m: True)
    monkeypatch.setattr(bg_plugin, "_extract_boltzgen_cond_trans_tensors", lambda _m, proj_dtype=None: {
        "adaln_s_ln_s": torch.ones(32),
        "adaln_scale_w": torch.ones(32, 32),
        "adaln_scale_b": torch.zeros(32),
        "adaln_bias_w": torch.ones(32, 32),
        "w_swish": torch.ones(128, 32),
        "w_ab": torch.ones(64, 32),
        "w_ba": torch.ones(32, 64),
        "og_w": torch.ones(32, 32),
        "og_b": torch.zeros(32),
        "eps_a": 1e-5,
        "eps_s": 1e-5,
    })
    monkeypatch.setattr(bg_plugin, "_get_non_inference_workspace", lambda _d: torch.empty(16, dtype=torch.uint8))
    monkeypatch.setattr(bg_plugin, "_get_empty_tensor", lambda d, dt: torch.empty(0, dtype=dt, device=d))
    monkeypatch.setattr(bg_plugin, "_resolve_cuda_arch_for_device", lambda _d: 0)
    monkeypatch.setattr(bg_plugin, "_get_boltzgen_cond_trans_f32_op", lambda _t, _o: _fake_f32_op)
    monkeypatch.setattr(torch_ops, "boltzgen_cond_trans_fwd", _fake_bf16_op)
    monkeypatch.setattr(bg_plugin, "maybe_verify_output", lambda _p, _o, _m, _ref, out: out)

    res = bg_plugin.patch_boltzgen_cond_trans(mod)
    assert res.active is True
    try:
        # 1. Default AFM_PRECISION=exact (unset) & CAST_FP32 unset -> helper stays True, dispatch auto-routes f32!
        monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", raising=False)
        monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)
        monkeypatch.setenv("AFM_PRECISION", "exact")
        assert bg_plugin._boltzgen_cond_trans_cast_fp32_enabled() is True
        with torch.no_grad():
            out_exact = mod(a, s)
        assert calls[-1] == "f32" and torch.allclose(out_exact, a + 1.0)

        # 2. Explicit AFM_BOLTZGEN_COND_TRANS_CAST_FP32=1 stays on bf16 path.
        monkeypatch.setenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", "1")
        with torch.no_grad():
            _ = mod(a, s)
        assert calls[-1] == "bf16"

        # 3. AFM_PRECISION=fast (CAST_FP32 unset) stays on bf16 path.
        monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", raising=False)
        monkeypatch.setenv("AFM_PRECISION", "fast")
        with torch.no_grad():
            _ = mod(a, s)
        assert calls[-1] == "bf16"

        # 4. AFM_DIFF_STRICT_FP32=1 with f32 op absent declines cleanly (never silently casts).
        monkeypatch.setenv("AFM_DIFF_STRICT_FP32", "1")
        monkeypatch.setattr(bg_plugin, "_get_boltzgen_cond_trans_f32_op", lambda _t, _o: None)
        monkeypatch.setattr(
            bg_plugin,
            "_prepare_cuda_bf16_inputs",
            lambda inputs, allow_cast_fp32=True: (False, inputs, tuple(t.dtype for t in inputs), "fp32_exact_mode")
            if not allow_cast_fp32
            else (True, inputs, tuple(t.dtype for t in inputs), "ok"),
        )
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            out_fb = mod(a, s)
        assert torch.allclose(out_fb, a + s)
        declines = afm_contract.get_dispatch_stats()["by_plugin"]["boltzgen"]["declines"]
        assert declines.get("boltzgen_cond_trans_fwd:fp32_exact_mode", 0) == 1
    finally:
        bg_plugin.unpatch_instance_method(mod, "forward", "boltzgen")
