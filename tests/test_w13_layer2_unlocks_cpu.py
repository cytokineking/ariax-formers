# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification tests for Wave 13 Track W13-C Layer-2 unlocks."""
from __future__ import annotations

import importlib
import inspect
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.plugins import protenix as ptx_plugin
from ariax_formers.torch import diffusion_graph as dg_mod
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, NormKind, OpFlag

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _freeze(mod: nn.Module) -> nn.Module:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def _install_fake_mod(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent_name = ".".join(parts[:i])
        if parent_name not in sys.modules:
            pkg = types.ModuleType(parent_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent_name, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        if isinstance(v, type):
            v.__module__ = name
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# Reusable minimal PyTorch test modules
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, affine: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out * self.weight if self.weight is not None else out


class _AdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int, *, rms: bool = False) -> None:
        super().__init__()
        self.layernorm_a = _RMSNorm(c_a, affine=False) if rms else nn.LayerNorm(c_a, elementwise_affine=False)
        self.layernorm_s = _RMSNorm(c_s, affine=True) if rms else nn.LayerNorm(c_s, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_s_nobias = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sn = self.layernorm_s(s)
        return self.layernorm_a(a) * torch.sigmoid(self.linear_s(sn)) + self.linear_s_nobias(sn)


class _CondTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, *, factor: int = 2, fused_fc12: bool = False, rms: bool = False) -> None:
        super().__init__()
        self.adaln = _AdaLN(c_a, c_s, rms=rms)
        h = c_a * factor
        self.fused_fc12 = fused_fc12
        if fused_fc12:
            self.fc12 = nn.Linear(c_a, 2 * h, bias=False)
            self.fc3 = nn.Linear(h, c_a, bias=False)
        else:
            self.fc1 = nn.Linear(c_a, h, bias=False)
            self.fc2 = nn.Linear(c_a, h, bias=False)
            self.fc3 = nn.Linear(h, c_a, bias=False)
        self.output_projection_linear = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        if self.fused_fc12:
            g, v = self.fc12(h).chunk(2, dim=-1)
            out = self.fc3(F.silu(g) * v)
        else:
            out = self.fc3(F.silu(self.fc1(h)) * self.fc2(h))
        return out * torch.sigmoid(self.output_projection_linear(s))


class _AtomBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, h_s: int, *, chained: bool = True) -> None:
        super().__init__()
        self.attention_pair_bias = nn.Module()
        self.attention_pair_bias.n_heads = h_s
        self.attention_pair_bias.adaln = _AdaLN(c_a, c_s)
        if chained:
            self.attention_pair_bias.layernorm_kv = _AdaLN(c_a, c_s)
        self.attention_pair_bias.norm_z = nn.LayerNorm(c_z, bias=False)
        self.attention_pair_bias.linear_z = nn.Linear(c_z, h_s, bias=False)
        self.attention_pair_bias.linear_q = nn.Linear(c_a, c_a, bias=True)
        self.attention_pair_bias.linear_k = nn.Linear(c_a, c_a, bias=False)
        self.attention_pair_bias.linear_v = nn.Linear(c_a, c_a, bias=False)
        self.attention_pair_bias.linear_g = nn.Linear(c_a, c_a, bias=False)
        self.attention_pair_bias.linear_o = nn.Linear(c_a, c_a, bias=False)
        self.attention_pair_bias.output_projection_linear = nn.Linear(c_s, c_a, bias=True)
        self.conditioned_transition_block = _CondTrans(c_a, c_s, factor=2)

    def forward(self, q_l: torch.Tensor, c_l: torch.Tensor, p_lm: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        _ = (c_l, p_lm, mask)
        return q_l


class AtomTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_a: int = 64, c_s: int = 64, c_z: int = 16, h_s: int = 2, *, chained: bool = True) -> None:
        super().__init__()
        self.atoms_per_window_queries = 32
        self.atoms_per_window_keys = 128
        self.n_queries = 32
        self.n_keys = 128
        self.layers = nn.ModuleList([_AtomBlock(c_a, c_s, c_z, h_s, chained=chained) for _ in range(n_blocks)])

    def forward(
        self,
        q_l: torch.Tensor,
        c_l: torch.Tensor,
        p_lm: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        use_memory_efficient_kernel: bool = False,
        use_triton: bool = False,
        n_queries: int = 32,
        n_keys: int = 128,
    ) -> torch.Tensor:
        _ = (c_l, p_lm, mask, use_memory_efficient_kernel, use_triton, n_queries, n_keys)
        return q_l


class _DiffBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, h_s: int, *, precomp: bool = False, fused_fc12: bool = False, rms: bool = False) -> None:
        super().__init__()
        self.attention = nn.Module()
        self.attention.n_heads = h_s
        self.attention.adaln = _AdaLN(c_a, c_s, rms=rms)
        if not precomp:
            self.attention.norm_z = nn.LayerNorm(c_z, bias=False)
            self.attention.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.attention.proj_q = nn.Linear(c_a, c_a, bias=True)
        self.attention.proj_k = nn.Linear(c_a, c_a, bias=False)
        self.attention.proj_v = nn.Linear(c_a, c_a, bias=False)
        self.attention.proj_g = nn.Linear(c_a, c_a, bias=False)
        self.attention.proj_o = nn.Linear(c_a, c_a, bias=False)
        self.attention.output_projection_linear = nn.Linear(c_s, c_a, bias=True)
        self.transition = _CondTrans(c_a, c_s, factor=2, fused_fc12=fused_fc12, rms=rms)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        _ = (s, z)
        return a


class DiffusionTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_a: int = 128, c_s: int = 64, c_z: int = 64, h_s: int = 4, *, precomp: bool = False, fused_fc12: bool = False, rms: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DiffBlock(c_a, c_s, c_z, h_s, precomp=precomp, fused_fc12=fused_fc12, rms=rms) for _ in range(n_blocks)])

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        structural_pair_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (s, z, structural_pair_attn_bias)
        return a


_AtomTransformer = AtomTransformer
_DiffTransformer = DiffusionTransformer


# ---------------------------------------------------------------------------
# 1a. OpenDDE-v2 / Protenix-v2 AtomTransformer c_z=0 strip & raw pair projection
# ---------------------------------------------------------------------------


def test_atom_transformer_cz0_strips_ln_z_and_projects_raw_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    at = _freeze(_AtomTransformer(n_blocks=2, c_a=64, c_s=64, c_z=16, h_s=2, chained=True))

    seen_packs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_atom_calls: list[tuple[tuple[int, ...], int]] = []
    orig_pack = afm_convert.pack_pairformer_slab

    def _spy_pack(weights_dict: dict[str, Any], **kw: Any) -> torch.Tensor:
        seen_packs.append((dict(weights_dict), dict(kw)))
        return orig_pack(weights_dict, **kw)

    def _spy_atom_fwd(a: torch.Tensor, s_cond: torch.Tensor, pb: torch.Tensor, *rest: Any, **kw: Any) -> torch.Tensor:
        seen_atom_calls.append((tuple(int(d) for d in pb.shape), int(kw["op_flags"])))
        return a + pb.mean() * 0.0 + 1.0

    monkeypatch.setattr(afm_convert, "pack_pairformer_slab", _spy_pack)
    monkeypatch.setattr(torch_ops, "atom_transformer_fwd", _spy_atom_fwd)

    # First verify via convert()
    rep = afm_convert.convert(at, verify=False, verbose=False)
    assert rep.total_converted == 1
    q = torch.randn(1, 32, 64)
    c = torch.randn(1, 32, 64)
    p = torch.randn(1, 1, 32, 128, 16)
    with torch.no_grad():
        out = at(q_l=q, c_l=c, p_lm=p, use_memory_efficient_kernel=False, use_triton=False, n_queries=32, n_keys=128)
    assert torch.allclose(out, q + 1.0)
    assert len(seen_packs) == 1
    w_packed, kw_packed = seen_packs[0]
    assert kw_packed["c_z"] == 0
    assert kw_packed["op_flags"] & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
    assert kw_packed["op_flags"] & int(OpFlag.SINGLE_PER_BLOCK_BIAS)
    assert not any(k.endswith((".apb.ln_z.w", ".apb.ln_z.b", ".apb.z.w", ".apb.z.b", ".ln_z_scale", ".z_proj_w")) for k in w_packed)
    assert seen_atom_calls[0][0] == (2, 1, 2, 32, 128)
    afm_convert.unconvert(at)

    # Next verify via boltz2.patch_atom_transformer_module (Protenix-v2 401/402 unlock!)
    at2 = _freeze(_AtomTransformer(n_blocks=2, c_a=64, c_s=64, c_z=16, h_s=2, chained=True))
    seen_packs.clear()
    seen_atom_calls.clear()
    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", _spy_pack)
    orig_reg: Any = __import__("weakref").WeakKeyDictionary()
    res = b2_plugin.patch_atom_transformer_module(at2, plugin_name="protenix", orig_registry=orig_reg, default_kv_mode="chained")
    assert res.active is True
    try:
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            out2 = at2(q_l=q, c_l=c, p_lm=p, use_memory_efficient_kernel=True, use_triton=True, n_queries=32, n_keys=128)
            out3 = at2(q_l=q, c_l=c, p_lm=p, use_memory_efficient_kernel=True, use_triton=True, n_queries=32, n_keys=128)
        assert torch.allclose(out2, q + 1.0) and torch.allclose(out3, q + 1.0)
        assert len(seen_packs) == 1
        assert seen_packs[0][1]["c_z"] == 0
        assert not any(k.endswith((".apb.ln_z.w", ".apb.z.w")) for k in seen_packs[0][0])
        assert seen_atom_calls[0][0] == (2, 1, 2, 32, 128)
        assert seen_atom_calls[0][1] & int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
        stats = afm_contract.get_dispatch_stats()["by_plugin"]["protenix"]
        assert stats["dispatches"]["atom_transformer_fwd:cpu"] == 2
        assert not stats.get("declines")
    finally:
        b2_plugin.unpatch_instance_method(at2, "forward", "protenix")


# ---------------------------------------------------------------------------
# 1b. OpenDDE-v2 DiffusionTransformer extra_attn_bias & bias_projection_pack_v2
# ---------------------------------------------------------------------------


def test_diffusion_extra_attn_bias_and_v2_proj_slab_hoist(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1)
    dt = _freeze(_DiffTransformer(n_blocks=2, c_a=128, c_s=64, c_z=64, h_s=4, precomp=False))
    a = torch.randn(1, 6, 128)
    s = torch.randn(1, 6, 64)
    z = torch.randn(1, 6, 6, 64)

    # Verify _normalize_extra_attn_bias_for_precompute splits 2D-squeezable vs multi-head shapes.
    eb_2d, post_2d = b2_plugin._normalize_extra_attn_bias_for_precompute(torch.zeros(6, 6), n_blocks=2, h_s=4, seq_len=6)
    assert eb_2d is not None and eb_2d.shape == (6, 6) and post_2d is None
    eb_1ll, post_1ll = b2_plugin._normalize_extra_attn_bias_for_precompute(torch.zeros(1, 6, 6), n_blocks=2, h_s=4, seq_len=6)
    assert eb_1ll is not None and eb_1ll.shape == (6, 6) and post_1ll is None
    eb_11ll, post_11ll = b2_plugin._normalize_extra_attn_bias_for_precompute(torch.zeros(1, 1, 6, 6), n_blocks=2, h_s=4, seq_len=6)
    assert eb_11ll is not None and eb_11ll.shape == (6, 6) and post_11ll is None
    eb_hll, post_hll = b2_plugin._normalize_extra_attn_bias_for_precompute(torch.zeros(4, 6, 6), n_blocks=2, h_s=4, seq_len=6)
    assert eb_hll is None and post_hll is not None and post_hll.shape == (4, 6, 6)
    eb_thll, post_thll = b2_plugin._normalize_extra_attn_bias_for_precompute(torch.zeros(2, 4, 6, 6), n_blocks=2, h_s=4, seq_len=6)
    assert eb_thll is None and post_thll is not None and post_thll.shape == (2, 4, 6, 6)

    # Verify bias_projection_pack_v2 + diff_precompute_biases_v2 end-to-end on CPU ref.
    weights = afm_convert._extract_diffusion_tensors(dt, precomputed_bias=False)
    proj_info = b2_plugin._get_or_build_diff_bias_proj_slab_v2(
        dt,
        lambda: weights,
        n_blocks=2,
        c_z=64,
        h_s=4,
        norm_kind=int(NormKind.LAYER),
        eps_norm=1e-5,
        device=torch.device("cpu"),
    )
    assert proj_info is not None
    proj_slab, proj_flags = proj_info
    assert bool(getattr(proj_slab, "_afm_bias_proj_v2", False))
    assert proj_flags == 1  # ln_z_scale only (no bias on norm_z or proj_z)

    for eb_shape in ((6, 6), (1, 6, 6), (1, 1, 6, 6), (4, 6, 6), (1, 4, 6, 6), (2, 4, 6, 6)):
        eb = torch.randn(*eb_shape)
        res = b2_plugin._try_diff_precompute_biases(
            z,
            proj_slab,
            torch.empty(0, dtype=torch.uint8),
            model_kind=int(ModelKind.DIFFUSION),
            op_flags=int(OpFlag.SINGLE_APB),
            n_blocks=2,
            h_s=4,
            eps_norm=1e-5,
            extra_attn_bias=eb,
            projection_slab=proj_slab,
            source_layout=0,
            z_channels=64,
            proj_flags=proj_flags,
            norm_kind=int(NormKind.LAYER),
            mask_bias=-1e9,
        )
        assert res is not None
        bias_out = res[0]
        assert bias_out.shape == (2, 4, 6, 6)
        assert torch.isfinite(bias_out).all()

    # Verify convert() succeeds with structural_pair_attn_bias (zero extra_attn_bias_precompute_failed!)
    captured_z_shapes: list[tuple[int, ...]] = []
    orig_dt = torch.ops.ariax_formers.diff_transformer_fwd

    def _spy_dt(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        captured_z_shapes.append(tuple(int(d) for d in args[2].shape))
        return args[0] + 0.25, torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _spy_dt)
    rep = afm_convert.convert(dt, verify=False, verbose=False)
    assert rep.total_converted == 1
    try:
        eb = torch.randn(1, 4, 6, 6)
        with torch.no_grad():
            o1 = dt(a, s, z, structural_pair_attn_bias=eb)
            o2 = dt(a, s, z, structural_pair_attn_bias=eb)
        assert torch.allclose(o1, a + 0.25) and torch.allclose(o2, a + 0.25)
        assert captured_z_shapes == [(2, 4, 6, 6), (2, 4, 6, 6)]
    finally:
        afm_convert.unconvert(dt)
        _ = orig_dt

    # Shared precomputed [1, H, L, L] + extra_attn_bias folds cleanly without crashing.
    dt_p = _freeze(_DiffTransformer(n_blocks=2, c_a=128, c_s=64, c_z=64, h_s=4, precomp=True))
    rep_p = afm_convert.convert(dt_p, verify=False, verbose=False)
    assert rep_p.total_converted == 1
    captured_z_shapes.clear()
    try:
        with torch.no_grad():
            op = dt_p(a, s, torch.randn(1, 4, 6, 6), structural_pair_attn_bias=torch.randn(1, 4, 6, 6))
        assert torch.allclose(op, a + 0.25)
        assert captured_z_shapes == [(4, 6, 6)]
    finally:
        afm_convert.unconvert(dt_p)


# ---------------------------------------------------------------------------
# 1c. OpenDDE-v2 structural_token_refiner asymmetric single_trans_factor=4
# ---------------------------------------------------------------------------


def test_asymmetric_single_trans_factor_detection_and_feature_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    arch = afm_convert.ArchitectureDescriptor(
        family="pairformer",
        dialect="opendde",
        model_kind=int(ModelKind.PROTENIX_V2),
        n_blocks=2,
        C_z=256,
        C_mid=256,
        H_tri=8,
        D_tri=32,
        C_s=512,
        H_s=16,
        D_s=32,
        trans_factor=2,
        pair_trans_hidden=512,
        single_trans_hidden=2048,
        norm_kind="LN",
        trans_kind="swiglu",
        op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
    )
    assert afm_convert._infer_single_trans_factor(arch) == 4

    # When pack_pairformer_slab gains single_trans_factor (Track W13-A), convert() detects & uses it.
    passed_kw: list[dict[str, Any]] = []

    def _mock_pack_v2(
        weights_dict: Any,
        *,
        device: Any,
        model_kind: int,
        op_flags: int,
        n_blocks: int,
        c_z: int,
        c_z_mid: int,
        c_s: int,
        c_m: int,
        h_tri: int,
        d_tri: int,
        h_s: int,
        d_s: int,
        h_m: int,
        d_m: int,
        trans_factor: int,
        single_trans_factor: int = 0,
        **kw: Any,
    ) -> torch.Tensor:
        passed_kw.append({"trans_factor": trans_factor, "single_trans_factor": single_trans_factor})
        return torch.empty(16, dtype=torch.uint8)

    monkeypatch.setattr(afm_convert, "pack_pairformer_slab", _mock_pack_v2)
    ok, name = afm_convert._pack_accepts_asymmetric_single_tf()
    assert ok is True and name == "single_trans_factor"

    # When older ops.py lacks single_trans_factor, CUDA fails open cleanly instead of crashing.
    def _mock_pack_old(weights_dict: Any, *, device: Any, trans_factor: int = 2, **kw: Any) -> torch.Tensor:
        return torch.empty(16, dtype=torch.uint8)

    monkeypatch.setattr(afm_convert, "pack_pairformer_slab", _mock_pack_old)
    ok_old, _ = afm_convert._pack_accepts_asymmetric_single_tf()
    assert ok_old is False


# ---------------------------------------------------------------------------
# 3a & 3b. Standalone ESMFold2 DiffusionTransformer (token_hidden_states) & SWA
# ---------------------------------------------------------------------------


class _BiohubEf2AttnBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, h_s: int) -> None:
        super().__init__()
        self.num_heads = h_s
        self.adaln = _AdaLN(c_a, c_s)
        self.norm_z = nn.LayerNorm(c_z, bias=False)
        self.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.q_proj = nn.Linear(c_a, c_a, bias=True)
        self.kv_proj = nn.Linear(c_a, 2 * c_a, bias=False)
        self.g_proj = nn.Linear(c_a, c_a, bias=False)
        self.out_proj = nn.Linear(c_a, c_a, bias=False)
        self.out_gate = nn.Linear(c_s, c_a, bias=True)


class _BiohubEf2TransBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, factor: int = 2) -> None:
        super().__init__()
        self.adaln = _AdaLN(c_a, c_s)
        self.lin_swish = nn.Linear(c_a, 2 * c_a * factor, bias=False)
        self.lin_out = nn.Linear(c_a * factor, c_a, bias=False)
        self.output_gate = nn.Linear(c_s, c_a, bias=True)


class _BiohubEf2Diff(nn.Module):
    def __init__(self, n_blocks: int = 2, c_a: int = 64, c_s: int = 32, c_z: int = 16, h_s: int = 4) -> None:
        super().__init__()
        self.attn_blocks = nn.ModuleList([_BiohubEf2AttnBlock(c_a, c_s, c_z, h_s) for _ in range(n_blocks)])
        self.transition_blocks = nn.ModuleList([_BiohubEf2TransBlock(c_a, c_s, factor=2) for _ in range(n_blocks)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_hidden_states: torch.Tensor,
        attention_bias: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        beta: float = 0.0,
        num_diffusion_samples: int = 1,
        inference_cache: Any = None,
    ) -> tuple[torch.Tensor, list[Any]]:
        _ = (token_hidden_states, attention_bias, token_mask, beta, num_diffusion_samples, inference_cache)
        return hidden_states, []


class _UnnamedInnerSwa(nn.Module):
    def __init__(self, c_atom: int = 64, h_s: int = 2, factor: int = 2) -> None:
        super().__init__()
        self.sliding_window = 128
        blk = nn.Module()
        blk.adaLN_modulation = nn.Linear(c_atom, 6 * c_atom, bias=True)
        attn = nn.Module()
        attn.num_heads = h_s
        attn.q_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.k_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.v_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.gate_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.out_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.q_norm = _RMSNorm(c_atom // h_s, affine=False)
        attn.k_norm = _RMSNorm(c_atom // h_s, affine=False)
        blk.self_attn = attn
        mlp = nn.Module()
        mlp.gate_up_proj = nn.Linear(c_atom, 2 * c_atom * factor, bias=False)
        mlp.down_proj = nn.Linear(c_atom * factor, c_atom, bias=False)
        blk.mlp = mlp
        self.layers = nn.ModuleList([blk])

    def forward(
        self,
        hidden_states: torch.Tensor,
        c_l: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (c_l, rope_cos, rope_sin, atom_mask)
        return hidden_states


class _FakeEsmFold2AtomAttentionEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inner_stack = _UnnamedInnerSwa()

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        return self.inner_stack(x, c, cos, sin)


def test_esmfold2_standalone_diff_token_hidden_states_and_swa_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure esmfold2.py & esmc.py have zero runtime import dependency on esmfold2_pipeline.py.
    ef2_src = inspect.getsource(ef2_plugin)
    esmc_src = inspect.getsource(esmc_plugin)
    assert "from ariax_formers.plugins.esmfold2_pipeline" not in ef2_src
    assert "from ariax_formers.plugins.esmfold2_pipeline" not in esmc_src

    _install_fake_mod(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2",
        EsmFold2DiffusionTransformer=_BiohubEf2Diff,
        EsmFold2AtomAttentionEncoder=_FakeEsmFold2AtomAttentionEncoder,
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda *args: (args[0] + 2.0, torch.empty((0,), dtype=torch.uint8)),
    )
    swa_hits: list[int] = []
    monkeypatch.setattr(
        torch_ops,
        "atom_swa_transformer_fwd",
        lambda a, *args, **kw: (swa_hits.append(int(kw["half_window"])), a + 3.0)[1],
    )

    res = ef2_plugin.patch_esmfold2()
    assert res.active is True
    try:
        afm_contract.reset_dispatch_stats()
        dt = _freeze(_BiohubEf2Diff())
        h = torch.randn(1, 4, 64)
        s = torch.randn(1, 4, 32)
        z = torch.randn(1, 4, 4, 16)
        out_t, inter = dt(h, token_hidden_states=s, attention_bias=z, beta=0.0, num_diffusion_samples=1, inference_cache=None)
        assert inter == [] and torch.allclose(out_t, h + 2.0)

        # Non-zero beta fails open cleanly!
        out_fb, _ = dt(h, token_hidden_states=s, attention_bias=z, beta=0.5)
        assert torch.allclose(out_fb, h)

        # Renamed container EsmFold2AtomAttentionEncoder lazily discovers & patches inner SWA stack!
        enc = _freeze(_FakeEsmFold2AtomAttentionEncoder())
        ax = torch.randn(1, 16, 64)
        c = torch.randn(1, 16, 384)
        rc = torch.ones(1, 16, 32)
        rs = torch.zeros(1, 16, 32)
        _ = enc(ax, c, rc, rs)  # Lazily patches inner_stack BEFORE first forward -> immediate hit #1!
        out_swa = enc(ax, c, rc, rs)  # Hit #2!
        assert swa_hits == [64, 64]
        assert torch.allclose(out_swa, ax + 3.0)
        stats = afm_contract.get_dispatch_stats()["by_plugin"]["esmfold2"]
        assert stats["dispatches"]["diff_transformer_fwd:cpu"] == 1
        assert stats["dispatches"]["atom_swa_transformer_fwd:cpu"] == 2
    finally:
        ef2_plugin.unpatch_esmfold2()


# ---------------------------------------------------------------------------
# 3c. ESMC zero-spike host-staged slab pack & atomic OOM rollback
# ---------------------------------------------------------------------------


class _FakeHfEsmcLayer(nn.Module):
    def __init__(self, d: int = 64, ff: int = 64) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.self_attn = nn.Module()
        self.self_attn.q_norm = nn.LayerNorm(d, bias=False)
        self.self_attn.k_norm = nn.LayerNorm(d, bias=False)
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.v_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, ff, bias=False)
        self.mlp.up_proj = nn.Linear(d, ff, bias=False)
        self.mlp.down_proj = nn.Linear(ff, d, bias=False)
        for lin in (
            self.self_attn.q_proj,
            self.self_attn.k_proj,
            self.self_attn.v_proj,
            self.self_attn.o_proj,
            self.mlp.gate_proj,
            self.mlp.up_proj,
            self.mlp.down_proj,
        ):
            lin.weight.data = lin.weight.data.to(torch.bfloat16)


class _FakeHfEsmcModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 64, ff: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, d)
        self.layers = nn.ModuleList([_FakeHfEsmcLayer(d, ff) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)


def test_esmc_host_staged_zero_spike_pack_and_oom_rollback() -> None:
    torch.manual_seed(7)
    mod = _freeze(_FakeHfEsmcModel(n_layers=4, d=64, ff=64))
    spec = esmc_plugin._detect_hf_esmc_model(mod)
    assert spec is not None
    offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
        64, 64, n_layers=4, n_heads=1, attn_ln_has_bias=True, ffn_ln_has_bias=True
    )
    need_bytes = int(offs["data_offset"]) + 4 * int(offs["block_stride_bytes"])

    orig_q = [blk.self_attn.q_proj.weight.detach().clone() for blk in mod.layers]
    orig_g = [blk.mlp.gate_proj.weight.detach().clone() for blk in mod.layers]
    orig_ln = [blk.input_layernorm.weight.detach().clone() for blk in mod.layers]

    # Measure simulated device bytes right at slab allocation time: original params MUST already be freed!
    live_param_bytes_at_alloc: list[int] = []

    def _alloc_spy(nbytes: int, dev: torch.device) -> torch.Tensor:
        live = sum(int(p.numel()) * int(p.element_size()) for p in mod.layers.parameters())
        live_param_bytes_at_alloc.append(live)
        return esmc_plugin._alloc_aligned_host_u8(nbytes)

    def _pack_layer(ld: dict[str, torch.Tensor], dst: torch.Tensor, layer_idx: int) -> None:
        base = int(offs["data_offset"]) + layer_idx * int(offs["block_stride_bytes"])
        for fname, dt in (
            ("w_qkv", torch.bfloat16), ("w_o", torch.bfloat16), ("w_12", torch.bfloat16), ("w_3", torch.bfloat16),
            ("attn_ln_w", torch.float32), ("attn_ln_b", torch.float32), ("q_ln_w", torch.float32),
            ("k_ln_w", torch.float32), ("ffn_ln_w", torch.float32), ("ffn_ln_b", torch.float32),
        ):
            rel = int(offs.get(fname, -1))
            if rel < 0 or fname not in ld:
                continue
            tb = ld[fname].to(dtype=dt).contiguous().view(torch.uint8).reshape(-1)
            dst.narrow(0, base + rel, int(tb.numel())).copy_(tb)

    slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod,
        spec,
        torch.device("cpu"),
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=_alloc_spy,
        pack_layer_fn=_pack_layer,
    )
    assert live_param_bytes_at_alloc == [0]  # All original layer params freed BEFORE slab alloc!
    slab_ptr = int(slab.untyped_storage().data_ptr())
    for i, blk in enumerate(mod.layers):
        assert int(blk.self_attn.q_proj.weight.untyped_storage().data_ptr()) == slab_ptr
        assert torch.equal(blk.self_attn.q_proj.weight, orig_q[i])
        assert torch.equal(blk.mlp.gate_proj.weight, orig_g[i])
        assert torch.equal(blk.input_layernorm.weight, orig_ln[i])
    assert esmc_plugin._rematerialize_esmfold2_slab_backing(mod) > 0
    assert int(mod.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr()) != slab_ptr

    # Atomic OOM rollback during allocation AND mid-stream on layer 2.
    def _oom_alloc(_nbytes: int, _dev: torch.device) -> torch.Tensor:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
            alloc_slab_fn=_oom_alloc, pack_layer_fn=_pack_layer,
        )
    for i, blk in enumerate(mod.layers):
        assert blk.self_attn.q_proj.weight.shape == orig_q[i].shape
        assert torch.equal(blk.self_attn.q_proj.weight, orig_q[i])
        assert torch.equal(blk.input_layernorm.weight, orig_ln[i])

    def _fail_layer2(ld: dict[str, torch.Tensor], dst: torch.Tensor, layer_idx: int) -> None:
        if layer_idx == 2:
            raise RuntimeError("CUDA out of memory mid-pack")
        _pack_layer(ld, dst, layer_idx)

    with pytest.raises(RuntimeError, match="mid-pack"):
        esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
            alloc_slab_fn=lambda n, _d: esmc_plugin._alloc_aligned_host_u8(n),
            pack_layer_fn=_fail_layer2,
        )
    for i, blk in enumerate(mod.layers):
        assert blk.self_attn.q_proj.weight.shape == orig_q[i].shape
        assert torch.equal(blk.self_attn.q_proj.weight, orig_q[i])
        assert torch.equal(blk.mlp.gate_proj.weight, orig_g[i])


# ---------------------------------------------------------------------------
# 4. Outer whole-step AtomDiffusion graph & diff_edm_pre_v2 / post_v2 detection
# ---------------------------------------------------------------------------


def test_boltz2_atom_diffusion_graph_and_edm_v2_feature_detect(monkeypatch: pytest.MonkeyPatch) -> None:
    assert b2_plugin._try_diff_edm_pre_v2() is None
    assert b2_plugin._try_diff_edm_post_v2() is None
    has_real = b2_plugin._has_diff_edm_v2_ops()
    assert isinstance(has_real, bool)

    monkeypatch.setattr(torch_ops, "diff_edm_pre_v2", lambda x: x + 1.0, raising=False)
    monkeypatch.setattr(torch_ops, "diff_edm_post_v2", lambda x: x - 1.0, raising=False)
    assert b2_plugin._has_diff_edm_v2_ops() is True
    t = torch.zeros(2, 3)
    with torch.no_grad():
        assert torch.equal(b2_plugin._try_diff_edm_pre_v2(t), t + 1.0)
        assert torch.equal(b2_plugin._try_diff_edm_post_v2(t), t - 1.0)

    class _FakeAtomDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, *, r_noisy: torch.Tensor, times: torch.Tensor, s_trunk: torch.Tensor) -> torch.Tensor:
            return r_noisy + times + s_trunk * self.w

    class _FakeCapHandle:
        def __init__(self, replay_fn: Any) -> None:
            self.replays = 0
            self._replay_fn = replay_fn

        def replay(self) -> None:
            self.replays += 1
            self._replay_fn()

    handles: list[_FakeCapHandle] = []
    captures: list[int] = []

    def _fake_capture_backend(
        step_fn: Any,
        dyn_bufs: tuple[Any, ...],
        merged_static_kw: dict[str, Any],
        _warmup_iters: int,
    ) -> tuple[_FakeCapHandle, Any]:
        captures.append(1)
        static_out = step_fn(*dyn_bufs, **merged_static_kw)

        def _replay() -> None:
            static_out.copy_(step_fn(*dyn_bufs, **merged_static_kw))

        h = _FakeCapHandle(_replay)
        handles.append(h)
        return h, static_out

    ad = _freeze(_FakeAtomDiff())
    res = b2_plugin.patch_atom_diffusion_module(ad, capture_backend=_fake_capture_backend)
    assert res.active is True
    try:
        s_trunk = torch.full((2, 3), 2.0)
        r0 = torch.zeros(2, 3)
        t0 = torch.full((2, 3), 1.0)
        r1 = torch.ones(2, 3)
        t1 = torch.full((2, 3), 5.0)
        # Grad-enabled call must fail open cleanly without capturing.
        out_grad = ad(r_noisy=r0, times=t0, s_trunk=s_trunk)
        assert torch.allclose(out_grad, r0 + t0 + s_trunk)
        assert len(captures) == 0

        with torch.no_grad():
            out0 = ad(r_noisy=r0, times=t0, s_trunk=s_trunk)  # capture (runs warmup inside backend)
            assert torch.allclose(out0, r0 + t0 + s_trunk)
            out1 = ad(r_noisy=r1, times=t1, s_trunk=s_trunk)  # replay 1
            assert torch.allclose(out1, r1 + t1 + s_trunk)
            out2 = ad(r_noisy=r0, times=t1, s_trunk=s_trunk)  # replay 2
            assert torch.allclose(out2, r0 + t1 + s_trunk)
        assert len(captures) == 1
        assert handles[0].replays == 2
    finally:
        b2_plugin._reset_diff_graph_runner(ad)
        b2_plugin.unpatch_instance_method(ad, "forward", "boltz2")


# ---------------------------------------------------------------------------
# 5. Generic convert() adapters: fc12, RMSNorm AdaLN, D=36/48, OpenFold aliases, H_tri=16
# ---------------------------------------------------------------------------


def test_generic_convert_fc12_rmsnorm_openfold_aliases_and_htri16() -> None:
    # 5a. fc12 fused SwiGLU in DiffusionTransformer + RMSNorm AdaLN + D=36/48.
    dt_rms = _freeze(_DiffTransformer(n_blocks=2, c_a=144, c_s=64, c_z=64, h_s=4, fused_fc12=True, rms=True))
    cand_dt = afm_convert._build_diffusion_candidate(dt_rms, dt_rms.layers)
    assert cand_dt.pre_reject_reason == ""
    assert cand_dt.arch.norm_kind == "RMSNorm"
    assert cand_dt.arch.D_s == 36
    assert cand_dt.arch.trans_kind == "swiglu"

    dt_48 = _freeze(_DiffTransformer(n_blocks=2, c_a=384, c_s=64, c_z=64, h_s=8, fused_fc12=True, rms=True))
    cand_48 = afm_convert._build_diffusion_candidate(dt_48, dt_48.layers)
    assert cand_48.pre_reject_reason == ""
    assert cand_48.arch.D_s == 48

    # Nested ffn.fc12 in boltz2._resolve_transition_linears.
    nested_tr = nn.Module()
    nested_tr.ffn = nn.Module()
    nested_tr.ffn.fc12 = nn.Linear(32, 128, bias=False)
    nested_tr.ffn.w3 = nn.Linear(64, 32, bias=False)
    kind_n, parts_n = b2_plugin._resolve_transition_linears(nested_tr)  # type: ignore[misc]
    assert kind_n == "swiglu_fused" and parts_n["fused"] is nested_tr.ffn.fc12

    # 5b. RoPE-bearing module is NOT silently dispatched to non-RoPE kernel.
    class _RopeDiff(_DiffTransformer):
        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
            _ = (s, z, rope)
            return a

    rdt = _freeze(_RopeDiff(n_blocks=2, c_a=144, c_s=64, c_z=64, h_s=4, fused_fc12=True, rms=True))
    cand_rope = afm_convert._build_diffusion_candidate(rdt, rdt.layers)
    assert cand_rope.pre_reject_reason == "diffusion_rope_unsupported"

    # 5c. OpenFold / AlphaFlow evoformer_blocks & pairformer_blocks aliases.
    assert "evoformer_blocks" in afm_convert._CANDIDATE_LAYER_ATTRS
    assert "pairformer_blocks" in afm_convert._CANDIDATE_LAYER_ATTRS
    assert "tri_mul_outgoing" in b2_plugin._TM_OUT_ATTRS
    assert "tri_mul_incoming" in b2_plugin._TM_IN_ATTRS
    assert "tri_attn_start" in b2_plugin._TA_START_ATTRS
    assert "tri_attn_end" in b2_plugin._TA_END_ATTRS
    assert "pair_trans" in b2_plugin._TZ_ATTRS
    assert "single_trans" in b2_plugin._TS_ATTRS

    # 5d. H_tri=16 passes convert.py Stage 2 forward geometry validation.
    pf_arch = afm_convert.ArchitectureDescriptor(
        family="pairformer_noseq",
        dialect="generic_pairformer",
        model_kind=int(ModelKind.PROTENIX_V2),
        n_blocks=2,
        C_z=256,
        C_mid=256,
        H_tri=16,
        D_tri=32,
        trans_factor=2,
        pair_trans_hidden=512,
        norm_kind="LN",
        trans_kind="swiglu",
        op_flags=int(OpFlag.TRANS_SWIGLU),
    )
    class _UniformPFBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = nn.Module()
            self.tri_mul_in = nn.Module()
            self.tri_att_start = nn.Module()
            self.tri_att_end = nn.Module()
            self.pair_trans = nn.Module()

    dummy_pf = _freeze(nn.Module())
    dummy_pf.layers = nn.ModuleList([_UniformPFBlock(), _UniformPFBlock()])
    cand_h16 = afm_convert._CandidateSpec(
        path="",
        mod=dummy_pf,
        arch=pf_arch,
        detector="generic_structural",
        extractor=lambda _m: {},
    )
    desc_h16 = afm_convert._stage2_verify_candidate(
        cand_h16, enable_frozen_bwd=False, allow_fp8=False, prec_flags=0
    )
    assert desc_h16.eligible is True, desc_h16.reason
